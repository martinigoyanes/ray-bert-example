import glob
import logging
import os
from urllib.parse import urlparse

from fsspec import AbstractFileSystem
from hdfs_native.fsspec import HdfsFileSystem
from pyarrow.fs import copy_files, LocalFileSystem

from lib_cluster_utils import webhdfs_utils

logger = logging.getLogger(__name__)


def get_hdfsnative_filesystem() -> AbstractFileSystem:
    """Creates an fsspec-compatible filesystem object for HDFS using the Rust 'hdfs-native' client."""
    logger.info("Connecting to HDFS to find active NameNode...")

    hdfs_client = webhdfs_utils.get_fs()
    active_url = hdfs_client.url
    logger.info(f"Found active NameNode at: {active_url}")
    parsed_url = urlparse(active_url)
    active_host = parsed_url.hostname

    if not active_host:
        raise ValueError(f"Could not parse host from URL: {active_url}")

    ipc_port = int(os.environ.get("HADOOP_IPC_PORT", 8020))
    logger.info(f"Initializing HdfsNativeFileSystem (Rust) on {active_host}:{ipc_port}")
    return HdfsFileSystem(host=active_host, port=ipc_port)


def exists_dir(fs, path: str) -> bool:
    return fs.exists(path) and fs.isdir(path)


def exists_file(fs, path: str) -> bool:
    return fs.exists(path) and fs.isfile(path)


def download_dir(fs, src: str, dest: str) -> bool:
    if not exists_dir(fs, src):
        return False
    fs.mkdir(dest)
    lfs = LocalFileSystem()
    copy_files(
        source=src,
        destination=dest,
        source_filesystem=fs,
        destination_filesystem=lfs,
        chunk_size=1048576,  # 1MB
        use_threads=True,
    )
    return os.path.exists(dest) and os.path.isdir(dest)


def upload_dir(fs, src: str, dest: str) -> bool:
    if not os.path.exists(src):
        return False
    fs.mkdir(dest)
    lfs = LocalFileSystem()
    copy_files(
        source=src,
        destination=dest,
        source_filesystem=lfs,
        destination_filesystem=fs,
        chunk_size=1048576,  # 1MB
        use_threads=True,
    )
    return exists_dir(fs, dest)


def upload_file(fs, src: str, dest: str) -> bool:
    if not os.path.exists(src):
        return False
    lfs = LocalFileSystem()
    copy_files(
        source=src,
        destination=dest,
        source_filesystem=lfs,
        destination_filesystem=fs,
        chunk_size=1048576,  # 1MB
        use_threads=True,
    )
    return exists_file(fs, dest)


def upload_tensorboad_logs(local_dir, storage_path, run_name):
    logger.info("Uploading tensorboard logs...")
    fs = get_hdfsnative_filesystem()

    # Identify files matching the TensorBoard pattern
    tb_files = glob.glob(os.path.join(local_dir, "events.out.tfevents*"))

    if not tb_files:
        logger.warning(f"No TensorBoard event files found in {local_dir}")
    else:
        trial_dir_name = os.path.basename(os.getcwd())
        remote_dest = os.path.join(storage_path, run_name, trial_dir_name)

        logger.info(f"Destination: {remote_dest}")

        for tb_file in tb_files:
            filename = os.path.basename(tb_file)
            remote_path = os.path.join(remote_dest, filename)

            logger.info(f"Uploading: {remote_path} ...")
            upload_file(fs=fs, src=tb_file, dest=remote_path)
