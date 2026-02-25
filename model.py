import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torchmetrics import AUROC, F1Score, Precision, Recall
from transformers import BertConfig, BertModel, PreTrainedTokenizerFast



class SupervisedBertModel(pl.LightningModule):
    """Dual-encoder model"""

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerFast,
        context_window: int = 1024,
        hidden_size: int = 128,
        num_layers: int = 6,
        lr: float = 1e-4,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["tokenizer"])
        self.lr = lr
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma

        config = BertConfig(
            vocab_size=tokenizer.vocab_size,
            max_position_embeddings=context_window,
            hidden_size=hidden_size,
            num_hidden_layers=num_layers,
            num_attention_heads=8,
            intermediate_size=hidden_size * 4,
            attn_implementation="sdpa",
        )

        # Shared encoder for both history and current payment
        self.encoder = BertModel(config, add_pooling_layer=True)

        # trade-off speed for less memory of the gradient
        self.encoder.gradient_checkpointing_enable()

        # Classification head: concat(history_emb, current_emb) -> logit
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size, 1),
        )

        # Metrics
        self.train_precision = Precision(task="binary")
        self.train_recall = Recall(task="binary")
        self.train_f1 = F1Score(task="binary")
        self.val_precision = Precision(task="binary")
        self.val_recall = Recall(task="binary")
        self.val_f1 = F1Score(task="binary")
        self.val_auroc = AUROC(task="binary")

    def forward(
        self,
        history_ids: torch.Tensor,
        history_mask: torch.Tensor,
        current_ids: torch.Tensor,
        current_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Encode history and current payment, then classify.

        To support DDP with gradient checkpointing, we must pass both inputs through the
        shared encoder in a single forward pass by concatenating along the batch dimension.
        Calling self.encoder() twice in the same forward pass causes DDP hooks to fire twice.
        """
        # 1. Concatenate along batch dimension
        # history_ids: (B, L), current_ids: (B, L) -> combined_ids: (2B, L)
        combined_ids = torch.cat([history_ids, current_ids], dim=0)
        combined_mask = torch.cat([history_mask, current_mask], dim=0)

        # 2. Single forward pass through the encoder
        outputs = self.encoder(combined_ids, combined_mask).pooler_output  # (2B, H)

        # 3. Split back into history and current embeddings
        # chunk(2) splits the (2B, H) tensor into two (B, H) tensors
        history_emb, current_emb = outputs.chunk(2, dim=0)

        # 4. Concatenate feature-wise for classification
        combined_features = torch.cat([history_emb, current_emb], dim=-1)  # (B, 2H)
        return self.classifier(combined_features).squeeze(-1)  # (B,)

    def _focal_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Focal loss for class imbalance."""
        bce = F.binary_cross_entropy_with_logits(logits, targets.float(), reduction="none")
        probs = torch.sigmoid(logits)
        p_t = probs * targets + (1 - probs) * (1 - targets)
        focal_weight = (1 - p_t) ** self.focal_gamma
        alpha_t = self.focal_alpha * targets + (1 - self.focal_alpha) * (1 - targets)
        return (alpha_t * focal_weight * bce).mean()

    def training_step(self, batch, batch_idx):
        logits = self(
            batch["history_text__input_ids"],
            batch["history_text__attn_mask"],
            batch["current_payment_text__input_ids"],
            batch["current_payment_text__attn_mask"],
        )
        labels = batch["label"]
        loss = self._focal_loss(logits, labels)
        preds = (torch.sigmoid(logits) > 0.5).int()

        self.train_precision(preds, labels)
        self.train_recall(preds, labels)
        self.train_f1(preds, labels)

        self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=True)
        self.log("train_precision", self.train_precision, on_step=False, on_epoch=True)
        self.log("train_recall", self.train_recall, on_step=False, on_epoch=True)
        self.log("train_f1", self.train_f1, on_step=False, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx):
        logits = self(
            batch["history_text__input_ids"],
            batch["history_text__attn_mask"],
            batch["current_payment_text__input_ids"],
            batch["current_payment_text__attn_mask"],
        )
        labels = batch["label"]
        loss = self._focal_loss(logits, labels)
        probs = torch.sigmoid(logits)
        preds = (probs > 0.5).int()

        self.val_precision(preds, labels)
        self.val_recall(preds, labels)
        self.val_f1(preds, labels)
        self.val_auroc(probs, labels)


        self.log("val_loss", loss, prog_bar=True)
        self.log("val_precision", self.val_precision, on_step=False, on_epoch=True)
        self.log("val_recall", self.val_recall, on_step=False, on_epoch=True)
        self.log("val_f1", self.val_f1, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val_auroc", self.val_auroc, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def configure_optimizers(self):
        return AdamW(self.parameters(), lr=self.lr)
