import polars as pl
import pyarrow as pa
import ray
from utils import get_hdfsnative_filesystem

# --- Configuration ---
DATA_PATH = ""

ALL_KEYS = # sorted([]) # In here there are feature names of our data
SEP_TOKEN = "</s>"

CURRENT_EXCLUDED_KEYS = {
    # feature names to exclude
}


def _format_struct_field(col: pl.Expr, key: str) -> pl.Expr:
    """Format a single struct field as <key>value, skipping nulls and empty strings."""
    value = col.round(2).cast(pl.Utf8) if key == "eur_amount" else col.cast(pl.Utf8)
    is_null_or_empty = value.is_null() | (value == "")
    tag = pl.lit(f"<{key}>")
    return pl.when(~is_null_or_empty).then(pl.concat_str([tag, value])).otherwise(pl.lit(""))


def _struct_to_text_expr(struct_col: str, keys: list[str] | None = None) -> pl.Expr:
    """Vectorized conversion of a struct column to text."""
    if keys is None:
        keys = ALL_KEYS
    field_exprs = [_format_struct_field(pl.col(struct_col).struct.field(k), k) for k in keys]
    return pl.concat_str(field_exprs)


def _list_struct_to_text_expr(list_col: str) -> pl.Expr:
    """Vectorized conversion of list<struct> column to text with separator."""
    field_exprs = [_format_struct_field(pl.element().struct.field(k), k) for k in ALL_KEYS]
    struct_text = pl.concat_str(field_exprs)
    return pl.col(list_col).list.eval(struct_text).list.join(SEP_TOKEN)


def _struct_to_text(struct: dict | None) -> str:
    """Convert a single payment struct to text."""
    if struct is None:
        return ""
    parts = []
    for k in ALL_KEYS:
        val = struct.get(k)
        if val is None or val == "":
            continue
        elif k == "feat_name_numeric":
            val_str = f"{val:.2f}"
        elif k == "feat_name_string_very_long":
            val_str = str(val)[:100]
        else:
            val_str = str(val)
        parts.append(f"<{k}>{val_str}")
    return "".join(parts)



def preprocess_finetune(batch: pa.Table) -> pa.Table:
    df = pl.from_arrow(batch)
    current_payment_keys = [k for k in ALL_KEYS if k not in CURRENT_EXCLUDED_KEYS]

    select_exprs = [
        _list_struct_to_text_expr("history").alias("history_text"),
        _struct_to_text_expr("current_payment", keys=current_payment_keys).alias("current_payment_text"),
        pl.col("label"),
    ]

    if "psp_reference" in df.columns:
        select_exprs.append(pl.col("psp_reference"))

    result = df.select(select_exprs)
    return result.to_arrow()


if __name__ == "__main__":
    from pyarrow.fs import FSSpecHandler, PyFileSystem

    fs = PyFileSystem(FSSpecHandler(get_hdfsnative_filesystem()))

    # dont specify parallelism to let Ray Data figure it out
    print(f"Reading raw data from {DATA_PATH}...")  # noqa: T201
    ds = ray.data.read_parquet(DATA_PATH, columns=["history", "current_payment", "label"], filesystem=fs)

    print("Formatting strings (removing leakage)...")  # noqa: T201
    ds_processed = ds.map_batches(preprocess_finetune, batch_format="pyarrow", batch_size=16_384)

    print(ds_processed.take_batch(1))

    # print(f"Writing text-only data to {OUTPUT_PATH}...")  # noqa: T201
    # ds_processed.write_parquet(OUTPUT_PATH, filesystem=fs, mode="overwrite")
