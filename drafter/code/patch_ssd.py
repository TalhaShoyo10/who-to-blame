import os
import sys

HELPERS_OLD = """    target_path = snapshot_download(args.target_model, cache_dir=args.hf_root)
    target_name = target_path.split("/models--", 1)[1].split("/snapshots/", 1)[0]

    draft_path = snapshot_download(args.draft_model, cache_dir=args.hf_root)
    draft_name = draft_path.split("/models--", 1)[1].split("/snapshots/", 1)[0]
"""
HELPERS_NEW = """    target_path = snapshot_download(args.target_model, cache_dir=args.hf_root)
    target_name = target_path.split("/models--", 1)[1].split("/snapshots/", 1)[0]

    if os.path.isdir(args.draft_model):
        draft_path = os.path.abspath(args.draft_model)
        draft_name = "local--" + os.path.basename(draft_path.rstrip("/"))
    else:
        draft_path = snapshot_download(args.draft_model, cache_dir=args.hf_root)
        draft_name = draft_path.split("/models--", 1)[1].split("/snapshots/", 1)[0]
"""
ARGS_OLD = """    parser.add_argument("--think", type=int, choices=[0, 1], default=0)
"""
ARGS_NEW = """    parser.add_argument("--think", type=int, choices=[0, 1], default=0)
    parser.add_argument("--seed", type=int, default=None)
"""
BENCH_OLD = """    args = parse_arguments()

    from securesd.engine.llm_engine import LLMEngine
"""
BENCH_NEW = """    args = parse_arguments()
    if args.seed is not None:
        import torch
        torch.manual_seed(args.seed)

    from securesd.engine.llm_engine import LLMEngine
"""

PATCHES = [("bench_helpers.py", HELPERS_OLD, HELPERS_NEW), ("bench_args.py", ARGS_OLD, ARGS_NEW), ("bench.py", BENCH_OLD, BENCH_NEW)]


def apply(repo):
    done = []
    for name, old, new in PATCHES:
        path = os.path.join(repo, "bench", name)
        src = open(path, encoding="utf-8").read()
        if new in src:
            done.append((name, "already applied"))
            continue
        if src.count(old) != 1:
            raise SystemExit("patch target not found exactly once in " + name)
        open(path, "w", encoding="utf-8").write(src.replace(old, new))
        done.append((name, "patched"))
    return done


def main():
    for name, state in apply(sys.argv[1]):
        print(name, state)


if __name__ == "__main__":
    main()
