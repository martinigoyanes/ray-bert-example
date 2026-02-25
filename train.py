import logging
import os
import tempfile

import pyarrow as pa
import pytorch_lightning as pl
import ray
import ray.train
import torch
from pytorch_lightning.callbacks import DeviceStatsMonitor
from pytorch_lightning.loggers import TensorBoardLogger
from ray.train import RunConfig, ScalingConfig
from ray.train.lightning import prepare_trainer, RayDDPStrategy, RayLightningEnvironment, RayTrainReportCallback
from ray.train.torch import TorchTrainer
from transformers import PreTrainedTokenizerFast

from model import SupervisedBertModel
from preprocess_data import preprocess_finetune
from utils import download_dir, get_hdfsnative_filesystem, upload_tensorboad_logs

logger = logging.getLogger("ray")

# TODO: Improve training randomness: data shuffling, ...

# --- Configuration ---
RAW_DATA_PATH = ""
REMOTE_TOKENIZER_PATH = ""
LOCAL_TOKENIZER_PATH = ""
RUN_NAME = ""
STORAGE_PATH = ""

CONTEXT_WINDOW = 4096  # 2048
TRAIN_BATCH_SIZE = 128  # 256
PREPROCESS_BATCH_SIZE = 2_048  # 65_536
ACCUMULATE_GRAD_BATCHES = 1 # 64  # 8M / (64 * 128) = 976 batches
SAMPLE_FRACTION = 0.10


class TokenizationActor:
    """Tokenizes and pads text. Masking is done on GPU in the model."""

    def __init__(self, txt_columns):
        logger.info("Loading tokenizer from HDFS...")
        temp_dir = tempfile.mkdtemp()
        download_dir(fs, REMOTE_TOKENIZER_PATH, temp_dir)
        self.tokenizer: PreTrainedTokenizerFast = PreTrainedTokenizerFast.from_pretrained(
            temp_dir, model_max_length=CONTEXT_WINDOW, padding_side="right"
        )
        self.txt_columns = txt_columns

    def __call__(self, batch: pa.Table):
        import gc

        # 1. Flatten all text columns into a single massive list
        all_text = []
        for col_name in self.txt_columns:
            all_text.extend(batch.column(col_name).to_pylist())

        # 2. Tokenize everything in one go
        encoded = self.tokenizer(
            all_text,
            truncation=True,
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            return_tensors="np",
        )

        # Free up the raw text strings immediately
        del all_text

        # 3. Unpack and reconstruct the batch
        processed_batch = {}
        batch_size = len(batch)

        # We just need to slice them back into chunks of size `batch_size`
        full_input_ids = encoded["input_ids"]
        full_attn_mask = encoded["attention_mask"]

        for i, col_name in enumerate(self.txt_columns):
            start = i * batch_size
            end = (i + 1) * batch_size

            # CRITICAL FIX: Force .copy() on the numpy slices.
            # If we return a view (slice), the entire `full_input_ids` buffer is kept alive in memory.
            # Even worse, when Ray serializes the dict into PyArrow, Arrow may serialize the ENTIRE
            # backing buffer for EACH column, duplicating the memory footprint exponentially.
            processed_batch[f"{col_name}__input_ids"] = full_input_ids[start:end].copy()
            processed_batch[f"{col_name}__attn_mask"] = full_attn_mask[start:end].copy()

        # Pass through labels if they exist
        if "label" in batch.column_names:
            processed_batch["label"] = batch.column("label").to_numpy().copy()

        # Explicitly release the large encoded dict and backing buffers before returning
        del encoded
        del full_input_ids
        del full_attn_mask
        gc.collect()

        return processed_batch


def train_func_per_worker(config):
    logger.info(f"{torch.backends.cuda.is_flash_attention_available()=}")

    # Construct model inside worker to avoid ray.put serialization overhead
    logger.info("Loading tokenizer from HDFS...")
    temp_dir = tempfile.mkdtemp()
    download_dir(fs, REMOTE_TOKENIZER_PATH, temp_dir)
    tokenizer: PreTrainedTokenizerFast = PreTrainedTokenizerFast.from_pretrained(
        temp_dir, model_max_length=CONTEXT_WINDOW, padding_side="right"
    )
    model = SupervisedBertModel(
        tokenizer=tokenizer,
        context_window=config["context_window"],
        lr=config["lr"],
        focal_alpha=config["focal_alpha"],
        focal_gamma=config["focal_gamma"],
    )

    # 3. Get the Data Shard for this worker
    train_ds = ray.train.get_dataset_shard("train")
    val_ds = ray.train.get_dataset_shard("val")

    # 3. Create Iterables
    train_dataloader = train_ds.iter_torch_batches(
        batch_size=config["batch_size"],
        prefetch_batches=config["prefetch_batches"],
        local_shuffle_buffer_size=config["local_shuffle_buffer_size"],
    )
    val_dataloader = val_ds.iter_torch_batches(
        batch_size=config["batch_size"],
        prefetch_batches=config["prefetch_batches"] * 4,
    )

    tb_logger = None
    rank = ray.train.get_context().get_world_rank()
    if rank == 0:
        tb_logger = TensorBoardLogger(
            save_dir=os.getcwd(),
            name="",
            version="",
        )

    # 4. Setup Lightning Trainer
    trainer = pl.Trainer(
        max_epochs=config["max_epochs"],
        accelerator="auto",
        devices="auto",
        precision="bf16-mixed",
        logger=tb_logger,
        enable_checkpointing=False,  # Ray handles checkpointing via RayTrainReportCallback
        strategy=RayDDPStrategy(),
        plugins=[RayLightningEnvironment()],
        callbacks=[RayTrainReportCallback(), DeviceStatsMonitor(cpu_stats=True)],
        profiler="simple",
        limit_train_batches=config.get("limit_train_batches", None),
        limit_val_batches=config.get("limit_val_batches", None),
        accumulate_grad_batches=config.get("accumulate_grad_batches", None),
        val_check_interval=config.get("val_check_interval", None),
        enable_progress_bar=True,  # clutters ray dashboard # but i want to see iter/s
    )

    # 5. Integrate & Fit
    # prepare_trainer validates the config matches Ray's environment
    trainer = prepare_trainer(trainer)

    torch.set_float32_matmul_precision("high")
    trainer.fit(model, train_dataloaders=train_dataloader, val_dataloaders=val_dataloader)

    if rank == 0:
        local_dir = os.path.join(tb_logger.save_dir, tb_logger.name)
        upload_tensorboad_logs(local_dir=local_dir, storage_path=config["storage_path"], run_name=config["run_name"])


if __name__ == "__main__":
    from pyarrow.fs import FSSpecHandler, PyFileSystem

    ctx = ray.data.DataContext.get_current()
    ctx.enable_rich_progress_bars = True
    ctx.use_ray_tqdm = False
    # if i do this below i dont get the ever increasing memory problem
    # ctx.execution_options.resource_limits = ctx.execution_options.resource_limits.copy(object_store_memory=30e9)

    fs = get_hdfsnative_filesystem()

    # configs
    tokenization_cfg = {
        "fn": TokenizationActor,
        "fn_constructor_kwargs": {
            "txt_columns": ["history_text", "current_payment_text"],
        },
        "batch_format": "pyarrow",
        "batch_size": PREPROCESS_BATCH_SIZE,
        "memory": 8 * 1024 * 1024 * 1024,  # 8GB
    }
    train_loop_cfg = {
        "batch_size": TRAIN_BATCH_SIZE,
        "max_epochs": 1,
        "prefetch_batches": 4,
        "storage_path": STORAGE_PATH,
        "run_name": RUN_NAME,
        "context_window": CONTEXT_WINDOW,
        "lr": 1e-4,
        "focal_alpha": 0.75,
        "focal_gamma": 1.5,
        "local_shuffle_buffer_size": 1024,
        "limit_train_batches": 1000,
        "limit_val_batches": 1000,
        "accumulate_grad_batches": ACCUMULATE_GRAD_BATCHES,
        # "val_check_interval": 100,  # 100 batches = 100 * 64 * 128 = 820k
    }

    # Limit read concurrency to 1 or 2. By default, Ray launches 1 read task per CPU.
    # On a 32-CPU node, 32 concurrent reads of heavily compressed Parquet files can
    # decompress into 30+ GB of Arrow tables instantly, overshooting the backpressure
    # limits before the executor can stop them.
    raw_ds = ray.data.read_parquet(
        RAW_DATA_PATH, columns=["history", "current_payment", "label"], filesystem=fs, concurrency=1
    )

    if SAMPLE_FRACTION < 1:
        raw_ds = raw_ds.random_sample(SAMPLE_FRACTION)

    # Use streaming split so we only read and preprocess the parquet file once.
    train_raw_ds, val_raw_ds = raw_ds.streaming_train_test_split(test_size=0.05, split_type="random", seed=42)

    # Preprocess to text FIRST to escape the inconsistent nested struct schemas
    # Limit concurrency to 1 task to match tokenization and act as a hard bottleneck
    # to prevent data production from outpacing the GPU.
    train_text_ds = train_raw_ds.map_batches(
        preprocess_finetune, batch_format="pyarrow", batch_size=512, compute=ray.data.TaskPoolStrategy(size=1)
    )

    val_text_ds = val_raw_ds.map_batches(
        preprocess_finetune, batch_format="pyarrow", batch_size=512, compute=ray.data.TaskPoolStrategy(size=4)
    )

    train_tokenized_ds = train_text_ds.map_batches(
        **tokenization_cfg,
        compute=ray.data.ActorPoolStrategy(size=1),
    )
    val_tokenized_ds = val_text_ds.map_batches(
        **tokenization_cfg,
        compute=ray.data.ActorPoolStrategy(size=4),
    )

    # # --- 2. Ray Train Configuration ---
    logger.info("Starting Ray Train...")

    trainer = TorchTrainer(
        train_loop_per_worker=train_func_per_worker,
        train_loop_config=train_loop_cfg,
        datasets={"train": train_tokenized_ds, "val": val_tokenized_ds},
        # dataset_config=DataConfig(datasets_to_split=["train"]),  # CRITICAL: Prevent double-buffering of val_ds
        scaling_config=ScalingConfig(num_workers=4, use_gpu=True, resources_per_worker={"CPU": 4, "GPU": 1}),
        run_config=RunConfig(
            storage_filesystem=PyFileSystem(FSSpecHandler(fs)),
            name=RUN_NAME,
            storage_path=STORAGE_PATH,
        ),
    )

    result = trainer.fit()
    logger.info(f"Training Complete. Results: {result.metrics}")
