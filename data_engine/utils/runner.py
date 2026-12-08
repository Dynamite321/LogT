"""Running a stage: logging, JSON files, sharding, and a resumable process pool."""

import json
import logging
import multiprocessing
import os

from tqdm import tqdm

logger = logging.getLogger(__name__)


class _TqdmHandler(logging.Handler):
    """Write log records with tqdm.write so they do not break the progress bar."""

    def emit(self, record):
        try:
            tqdm.write(self.format(record))
        except Exception:
            self.handleError(record)


def _not_http_info(record):
    """Drop the INFO line the HTTP clients log for every request."""
    return record.levelno >= logging.WARNING or not record.name.startswith(("httpx", "httpcore", "openai", "urllib3"))


def setup_logging(level=logging.INFO):
    handler = _TqdmHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s [%(process)d] %(message)s", datefmt="%H:%M:%S"))
    handler.addFilter(_not_http_info)
    logging.basicConfig(level=level, handlers=[handler], force=True)


def load_json(paths):
    """Load one JSON list, or several and concatenate them (e.g. the outputs of several shards)."""
    if isinstance(paths, str):
        paths = [paths]
    data = []
    for path in paths:
        with open(path) as f:
            data.extend(json.load(f))
    return data


def save_json(path, data):
    """Write atomically, so an interrupted run never leaves a truncated file behind."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def shard(items, shard_idx, num_shards):
    """Contiguous slice `shard_idx` of `num_shards`; the last shard takes the remainder."""
    if not 0 <= shard_idx < num_shards:
        raise ValueError(f"shard_idx must be in [0, {num_shards}), got {shard_idx}")
    size = len(items) // num_shards
    end = len(items) if shard_idx == num_shards - 1 else size * (shard_idx + 1)
    return items[size * shard_idx : end]


def qa_key(item):
    return (item["image_id"], item["qid"])


def run_tasks(worker, tasks, output_path, key, num_workers=8, save_every=25, should_stop=None, desc=None):
    """Run `worker` on every task in a process pool and save the results to output_path.

    Resumable: results already in output_path are kept and their tasks skipped, so rerunning the same command
    after a crash continues where it stopped. A worker returns a dict to keep, or None for a task that failed
    (it is tried again on the next run). `should_stop(results)` can end the run early.
    Results are saved every `save_every` tasks and at the end, sorted by key.
    """
    results = load_json(output_path) if os.path.exists(output_path) else []
    done = {key(r) for r in results}
    todo = [t for t in tasks if key(t) not in done]
    logger.info(f"{len(tasks)} tasks: {len(tasks) - len(todo)} already in {output_path}, {len(todo)} to run")

    if todo and not (should_stop and should_stop(results)):
        workers = min(num_workers, multiprocessing.cpu_count())
        # spawn (not fork): forking a process that has used network clients can hang. Each worker creates its own
        # API clients on first use.
        with multiprocessing.get_context("spawn").Pool(processes=workers, initializer=setup_logging) as pool:
            with tqdm(total=len(todo), desc=desc) as pbar:
                for result in pool.imap_unordered(worker, todo, chunksize=1):
                    if result is not None:
                        results.append(result)
                    pbar.update(1)
                    if pbar.n % save_every == 0:
                        save_json(output_path, results)
                    if should_stop and should_stop(results):
                        logger.info("Stopping early")
                        pool.terminate()
                        break

    results.sort(key=key)
    save_json(output_path, results)
    logger.info(f"Saved {len(results)} results to {output_path}")
    return results
