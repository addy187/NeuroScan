import gc
import subprocess
import sys
import time

models = [
    "convnext_tiny",
    "vit_base",
    "swin_tiny",
    "h_convnext_swin",
]

for model in models:
    print(f"\n{'='*60}")
    print(f"Starting {model}")
    print(f"{'='*60}", flush=True)

    start = time.time()

    command = [
        sys.executable, "-m", "src.train",
        "--manifest", "results/tables/multiclass_dedup_5fold.csv",
        "--model", model,
        "--out_dir", "results/final_benchmark",
        "--fold", "0",
        "--epochs", "20",
        "--batch_size", "4",
        "--lr", "1e-4",
        "--num_workers", "0",
    ]

    result = subprocess.run(command)

    print(
        f"{model} finished with exit code {result.returncode}. "
        f"Time: {(time.time()-start)/60:.2f} minutes",
        flush=True
    )

    if result.returncode != 0:
        print(f"Stopping because {model} failed.")
        sys.exit(result.returncode)

print("\nAll remaining models completed successfully!")
