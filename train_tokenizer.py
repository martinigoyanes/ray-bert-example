import numpy as np
import ray
from pyarrow import dataset as arrowds
from pyarrow.fs import FSSpecHandler, PyFileSystem
from tokenizers import decoders, models, pre_tokenizers, Tokenizer, trainers
from tokenizers.processors import TemplateProcessing
from transformers import PreTrainedTokenizerFast
from utils import get_hdfsnative_filesystem, upload_dir

from preprocess_data import ALL_KEYS, preprocess_finetune

# --- Configuration ---
RAW_DATA_PATH = ""
LOCAL_TOKENIZER_OUTPUT = ""
REMOTE_TOKENIZER_OUTPUT = ""
BATCH_SIZE = 131_072

SAMPLING_PROBABILITY = 0.1

KEY_TOKENS = [f"<{k}>" for k in ALL_KEYS]
TEXT_COLUMN = "history_text"

# Special Tokens
bos_token = "<cls>"
eos_token = "</s>"
unk_token = "<unk>"
pad_token = "<pad>"
cls_token = "<cls>"
sep_token = "</s>"
mask_token = "<mask>"
SPECIAL_TOKENS = list(set([bos_token, eos_token, unk_token, pad_token, cls_token, sep_token, mask_token] + KEY_TOKENS))

@ray.remote(num_cpus=24, memory=64 * 1024 * 1024 * 1024)
def train_tokenizer_from_raw(
    raw_data_path: str,
    special_tokens: list[str],
    text_column: str,
    batch_size: int,
    sampling_probability: float,
):
    def iterator():
        fs = PyFileSystem(FSSpecHandler(get_hdfsnative_filesystem()))
        dataset = arrowds.dataset(raw_data_path, filesystem=fs)
        seen, sample = 0, int(dataset.count_rows() * sampling_probability)
        for ix, batch in enumerate(dataset.to_batches(batch_size=batch_size)):
            if sampling_probability < 1.0:
                # Vectorized sampling: filter batch using numpy boolean mask
                mask = np.random.random(len(batch)) < sampling_probability
                batch = batch.filter(mask)
            if len(batch) > 0:
                seen += len(batch)
                if ix % 100 == 0:
                    print(f"Processed {seen=:,} of {sample=:,} rows... ({sampling_probability=})")

                # convert to text
                batch = preprocess_finetune(batch)

                yield batch.column(text_column).to_pylist()

    # 1. Setup Tokenizer
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(vocab_size=30_000, min_frequency=2, special_tokens=special_tokens, show_progress=True)

    # 3. Train
    print("Starting tokenizer training...")
    # We pass the generator function execution
    tokenizer.train_from_iterator(
        iterator(),
        trainer=trainer,
    )

    print("Training complete")
    return tokenizer


if __name__ == "__main__":
    tokenizer_ref = train_tokenizer_from_raw.remote(
        raw_data_path=RAW_DATA_PATH,
        special_tokens=SPECIAL_TOKENS,
        text_column=TEXT_COLUMN,
        batch_size=BATCH_SIZE,
        sampling_probability=SAMPLING_PROBABILITY,
    )
    tokenizer = ray.get(tokenizer_ref)

    # post processing
    tokenizer.post_processor = TemplateProcessing(
        single=f"{bos_token}:0 $A:0 {eos_token}:0",
        special_tokens=[(bos_token, tokenizer.token_to_id(bos_token)), (eos_token, tokenizer.token_to_id(eos_token))],
    )

    # save
    fast_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        additional_special_tokens=KEY_TOKENS,
        bos_token=bos_token,
        eos_token=eos_token,
        unk_token=unk_token,
        pad_token=pad_token,
        cls_token=cls_token,
        sep_token=sep_token,
        mask_token=mask_token,
        # this can be updated later at load time
        model_max_length=512,
        padding_side="right",
    )
    fast_tokenizer.save_pretrained(LOCAL_TOKENIZER_OUTPUT)

    upload_dir(fs=get_hdfsnative_filesystem(), src=LOCAL_TOKENIZER_OUTPUT, dest=REMOTE_TOKENIZER_OUTPUT)
    print(f"Tokenizer saved to {LOCAL_TOKENIZER_OUTPUT}")
