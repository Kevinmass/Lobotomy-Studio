"""
Command-Line Interface for AI Studio Local.

Provides the `ai-studio` CLI command for generating images and managing models.
"""

from __future__ import annotations

import argparse
import logging
import sys
from typing import Any, Dict, List, Optional

from core.config import get_default_config
from core.inference.engine import InferenceEngine
from core.models.registry import ModelRegistry
from core.pipelines.base import GenerationParams, GenerationResult
from core.storage.output import OutputManager
from core.utils.hardware import print_hardware_summary

logger = logging.getLogger(__name__)

from core.scheduler import Job, JobQueue, JobStatus, WorkerManager
from core.scheduler.retry import RetryPolicy
from core.storage import DatabaseManager

# Global job queue and database for async operations
_job_queue: JobQueue = None  # type: ignore[assignment]
_db: DatabaseManager = None  # type: ignore[assignment]
_worker: WorkerManager = None  # type: ignore[assignment]


def _ensure_job_system() -> tuple[JobQueue, DatabaseManager, WorkerManager]:
    """Lazy initialization of the job queue, database, and worker.

    Returns:
        Tuple of (JobQueue, DatabaseManager, WorkerManager).
    """
    global _job_queue, _db, _worker

    if _job_queue is None:
        from core.config import get_default_config

        config = get_default_config()
        retry_policy = RetryPolicy(
            max_retries=config.scheduler.max_retries,
            base_delay_seconds=config.scheduler.retry_delay_seconds,
        )
        _job_queue = JobQueue(
            max_size=config.scheduler.queue_capacity,
            retry_policy=retry_policy,
        )
        _db = DatabaseManager(config.storage.db_path)
        _worker = WorkerManager(
            job_queue=_job_queue,
            executor=_async_executor,
            num_workers=config.scheduler.max_concurrent_jobs,
            poll_interval=config.scheduler.poll_interval_seconds,
            retry_policy=retry_policy,
        )
        _worker.start()

    return _job_queue, _db, _worker


def _async_executor(job: Job) -> None:
    """Execute a generation job in the background.

    This function is called by the WorkerManager in a background thread.
    It handles the actual generation, saving outputs, and persisting results.

    Args:
        job: The job to execute.
    """
    from core.inference.engine import InferenceEngine
    from core.storage.output import OutputManager
    from core.pipelines.base import GenerationParams
    from datetime import datetime

    config = get_default_config()
    engine = InferenceEngine(config=config)
    output_manager = OutputManager(config=config)

    # Build params
    if job.pipeline_type == "txt2img":
        params = GenerationParams(
            prompt=job.prompt,
            negative_prompt=job.negative_prompt,
            width=job.width,
            height=job.height,
            num_inference_steps=job.num_inference_steps,
            guidance_scale=job.guidance_scale,
            seed=job.seed,
            batch_size=job.batch_size,
        )
    else:
        # For other pipeline types, use the base params (image params are loaded from job.params)
        params = GenerationParams(
            prompt=job.prompt,
            negative_prompt=job.negative_prompt,
            width=job.width,
            height=job.height,
            num_inference_steps=job.num_inference_steps,
            guidance_scale=job.guidance_scale,
            seed=job.seed,
            batch_size=job.batch_size,
        )

    params.validate()

    # Check if torch/diffusers are available
    if not engine.model_loader._torch_available:
        raise ImportError(
            "PyTorch is not installed. Cannot run generation.\n"
            "Install GPU dependencies with: pip install -r requirements/gpu.txt"
        )

    # Look up the model
    registry = engine.registry
    model_cfg = registry.get_model(job.model_id)
    if model_cfg is None:
        raise ValueError(f"Unknown model '{job.model_id}'")

    # Load the model
    import torch
    import time

    pipeline_obj = engine.model_loader.load_model(job.model_id)

    # Set up generator
    generator = None
    if params.seed is not None:
        generator = torch.Generator(device="cpu").manual_seed(params.seed)

    # Build inference kwargs
    kwargs = {
        "num_inference_steps": params.num_inference_steps,
        "guidance_scale": params.guidance_scale,
        "num_images_per_prompt": params.batch_size,
        "prompt": params.prompt,
        "width": params.width,
        "height": params.height,
    }
    if params.negative_prompt:
        kwargs["negative_prompt"] = params.negative_prompt
    if generator is not None:
        kwargs["generator"] = generator

    # Run inference
    start = time.time()
    result = pipeline_obj(**kwargs)
    elapsed = time.time() - start

    images = result.images if hasattr(result, "images") else []
    if not images:
        raise RuntimeError("No images were generated.")

    # Save images
    metadata = {
        "pipeline": job.pipeline_type,
        "model": job.model_id,
        "prompt": params.prompt,
        "negative_prompt": params.negative_prompt,
        "width": params.width,
        "height": params.height,
        "steps": params.num_inference_steps,
        "guidance_scale": params.guidance_scale,
        "seed": params.seed,
        "batch_size": params.batch_size,
        "elapsed_seconds": round(elapsed, 2),
    }

    saved_paths = output_manager.save_images(
        images, subdir=f"{job.pipeline_type}/{job.model_id}"
    )

    # Update job result
    import json
    job.result = result
    job.error = None

    # Persist to database
    from core.storage.models import JobRecord
    from datetime import datetime

    record = JobRecord(
        id=job.id,
        status=JobStatus.COMPLETED.value,
        prompt=job.prompt,
        model_id=job.model_id,
        pipeline_type=job.pipeline_type,
        priority=job.priority,
        max_retries=job.max_retries,
        retry_count=job.retry_count,
        negative_prompt=job.negative_prompt,
        width=job.width,
        height=job.height,
        num_inference_steps=job.num_inference_steps,
        guidance_scale=job.guidance_scale,
        seed=job.seed,
        batch_size=job.batch_size,
        error=None,
        result_images=json.dumps([str(p) for p in saved_paths]),
        elapsed_seconds=elapsed,
        created_at=job.created_at.isoformat(),
        started_at=job.started_at.isoformat() if job.started_at else None,
        completed_at=datetime.now().isoformat(),
    )
    _db.save_job(record)

    logger.info(f"Async job {job.short_id} completed: {len(images)} image(s) in {elapsed:.2f}s")


def main() -> None:
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        prog="ai-studio",
        description="AI Studio Local - Local AI image and video generation",
    )
    parser.add_argument(
        "--version",
        action="version",
        version="ai-studio-local 0.1.0",
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # -- generate command ----------------------
    gen_parser = subparsers.add_parser("generate", help="Generate an image")
    gen_parser.add_argument("--prompt", "-p", type=str, default="", help="Text prompt")
    gen_parser.add_argument(
        "--model", "-m", type=str, default="sd-turbo",
        help="Model ID or alias (default: sd-turbo)",
    )
    gen_parser.add_argument(
        "--negative-prompt", "-n", type=str, default=None,
        help="Negative prompt",
    )
    gen_parser.add_argument(
        "--mode", type=str, default=None,
        choices=["txt2img", "img2img", "inpainting", "upscaling", "video"],
        help="Pipeline mode (auto-detected if not specified)",
    )
    gen_parser.add_argument(
        "--img", type=str, default=None,
        help="Path to input image (for img2img, inpainting, upscaling)",
    )
    gen_parser.add_argument(
        "--mask", type=str, default=None,
        help="Path to mask image (for inpainting only)",
    )
    gen_parser.add_argument(
        "--strength", type=float, default=0.75,
        help="Strength of img2img transformation (0.0-1.0, default: 0.75)",
    )
    gen_parser.add_argument(
        "--upscale", type=int, default=None,
        choices=[2, 4],
        help="Upscaling factor (2 or 4, for upscaling mode)",
    )
    gen_parser.add_argument(
        "--width", "-w", type=int, default=512,
        help="Image width in pixels (default: 512)",
    )
    gen_parser.add_argument(
        "--height", type=int, default=512,
        help="Image height in pixels (default: 512)",
    )
    gen_parser.add_argument(
        "--steps", "-s", type=int, default=30,
        help="Number of inference steps (default: 30)",
    )
    gen_parser.add_argument(
        "--cfg-scale", "-c", type=float, default=7.0,
        help="CFG guidance scale (default: 7.0)",
    )
    gen_parser.add_argument(
        "--seed", type=int, default=None,
        help="Random seed for reproducibility",
    )
    gen_parser.add_argument(
        "--batch-size", "-b", type=int, default=1,
        help="Number of images to generate (default: 1)",
    )
    gen_parser.add_argument(
        "--device", type=str, default=None,
        choices=["auto", "cpu", "cuda", "mps"],
        help="Override compute device",
    )
    gen_parser.add_argument(
        "--output-dir", type=str, default=None,
        help="Custom output directory",
    )
    gen_parser.add_argument(
        "--async", action="store_true", dest="async_mode",
        help="Run generation asynchronously (queued as a background job)",
    )
    gen_parser.add_argument(
        "--workflow", type=str, default=None,
        help="Path to a workflow JSON file to execute",
    )
    gen_parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="Enable verbose logging",
    )

    # -- list command --------------------------
    list_parser = subparsers.add_parser("list", help="List available models")
    list_parser.add_argument(
        "--pipeline", "-p", type=str, default=None,
        help="Filter by pipeline type (txt2img, img2img, etc.)",
    )

    # -- info command --------------------------
    info_parser = subparsers.add_parser("info", help="Show system information")

    # -- jobs command (setup via jobs module) --
    from apps.cli.jobs import setup_jobs_subparser
    setup_jobs_subparser(subparsers)

    # -- Parse ----------------------------------
    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(0)

    # Configure logging
    log_level = logging.DEBUG if getattr(args, "verbose", False) else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%H:%M:%S",
    )

    # Route commands
    command_router = {
        "generate": _handle_generate,
        "list": _handle_list,
        "info": _handle_info,
        "jobs": _handle_jobs,
    }

    handler = command_router.get(args.command)
    if handler:
        handler(args)
    else:
        print(f"Unknown command: {args.command}. Use 'ai-studio --help' for usage.")
        sys.exit(1)


# --------------------------------------------------
# Command handlers
# --------------------------------------------------


def _handle_jobs(args: argparse.Namespace) -> None:
    """Handle the 'jobs' command."""
    job_queue, db, _ = _ensure_job_system()
    from apps.cli.jobs import handle_jobs_command
    handle_jobs_command(args, job_queue, db)


def _handle_generate(args: argparse.Namespace) -> None:
    """Handle the 'generate' command."""
    # Detect mode from flags if not specified
    mode = args.mode
    if mode is None:
        mode = _detect_mode_from_args(args)

    # Load input image if provided
    image = None
    mask_image = None
    if args.img:
        from core.utils.image_utils import load_image

        try:
            image = load_image(args.img)
            logging.info(f"Loaded input image: {args.img}")
        except Exception as e:
            print(f"Error loading image '{args.img}': {e}")
            sys.exit(1)

        if args.mask:
            try:
                mask_image = load_image(args.mask)
                logging.info(f"Loaded mask image: {args.mask}")
            except Exception as e:
                print(f"Error loading mask image '{args.mask}': {e}")
                sys.exit(1)

    # Build the appropriate params
    if mode == "img2img":
        from core.pipelines.image.img2img import Img2ImgParams

        params = Img2ImgParams(
            prompt=args.prompt or "",
            negative_prompt=args.negative_prompt,
            image=image,
            strength=args.strength,
            width=args.width,
            height=args.height,
            num_inference_steps=args.steps,
            guidance_scale=args.cfg_scale,
            seed=args.seed,
            batch_size=args.batch_size,
        )
    elif mode == "inpainting":
        from core.pipelines.image.inpainting import InpaintingParams

        params = InpaintingParams(
            prompt=args.prompt or "",
            negative_prompt=args.negative_prompt,
            image=image,
            mask_image=mask_image,
            width=args.width,
            height=args.height,
            num_inference_steps=args.steps,
            guidance_scale=args.cfg_scale,
            seed=args.seed,
            batch_size=args.batch_size,
        )
    elif mode == "upscaling":
        from core.pipelines.image.upscaling import UpscalingParams

        scale_factor = args.upscale or 2
        params = UpscalingParams(
            prompt=args.prompt or "",
            image=image,
            scale_factor=scale_factor,
            width=args.width,
            height=args.height,
            num_inference_steps=args.steps,
            guidance_scale=args.cfg_scale,
            seed=args.seed,
            batch_size=args.batch_size,
        )
    else:
        # Default: txt2img
        params = GenerationParams(
            prompt=args.prompt or "",
            negative_prompt=args.negative_prompt,
            width=args.width,
            height=args.height,
            num_inference_steps=args.steps,
            guidance_scale=args.cfg_scale,
            seed=args.seed,
            batch_size=args.batch_size,
        )

    # Validate params
    try:
        params.validate()
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)

    # ── ASYNC MODE ──────────────────────────
    if getattr(args, "async_mode", False):
        import json
        from datetime import datetime

        # Create a job and enqueue it
        job_params = {
            "prompt": args.prompt,
            "model_id": args.model,
            "negative_prompt": args.negative_prompt,
            "width": args.width,
            "height": args.height,
            "num_inference_steps": args.steps,
            "guidance_scale": args.cfg_scale,
            "seed": args.seed,
            "batch_size": args.batch_size,
        }

        job = Job(
            prompt=args.prompt or "",
            model_id=args.model,
            pipeline_type=mode,
            negative_prompt=args.negative_prompt,
            width=args.width,
            height=args.height,
            num_inference_steps=args.steps,
            guidance_scale=args.cfg_scale,
            seed=args.seed,
            batch_size=args.batch_size,
            priority=5,
            max_retries=3,
        )

        job_queue, db, _ = _ensure_job_system()
        job_queue.enqueue(job)

        # Persist initial job record to database
        from core.storage.models import JobRecord

        record = JobRecord(
            id=job.id,
            status=JobStatus.QUEUED.value,
            prompt=job.prompt,
            model_id=job.model_id,
            pipeline_type=job.pipeline_type,
            priority=job.priority,
            max_retries=job.max_retries,
            negative_prompt=job.negative_prompt,
            width=job.width,
            height=job.height,
            num_inference_steps=job.num_inference_steps,
            guidance_scale=job.guidance_scale,
            seed=job.seed,
            batch_size=job.batch_size,
            params_json=json.dumps(job_params),
            created_at=job.created_at.isoformat(),
        )
        db.save_job(record)

        print(f"⏳ Job {job.short_id} queued in async mode.")
        print(f"   Check status with: ai-studio jobs status {job.short_id}")
        print(f"   List all jobs with: ai-studio jobs list")
        return

    # ── SYNC MODE ───────────────────────────
    # Build engine
    config = get_default_config()

    # Override device if specified
    if args.device and args.device != "auto":
        config.hardware.device = args.device  # type: ignore[assignment]

    engine = InferenceEngine(config=config)
    output_manager = OutputManager(config=config)

    # Check if torch/diffusers are available
    if not engine.model_loader._torch_available:
        print(
            "PyTorch is not installed. Cannot run generation.\n"
            "Install GPU dependencies with:\n"
            "  pip install -r requirements/gpu.txt"
        )
        sys.exit(1)

    # Look up the model
    registry = engine.registry
    model_cfg = registry.get_model(args.model)
    if model_cfg is None:
        print(f"Error: Unknown model '{args.model}'. Use 'ai-studio list' to see available models.")
        sys.exit(1)

    # Print generation info
    print(f"Generating {params.batch_size} image(s)...")
    print(f"  Mode:    {mode}")
    print(f"  Model:   {args.model}")
    if args.prompt:
        print(f"  Prompt:  {args.prompt[:60]}{'...' if len(args.prompt) > 60 else ''}")
    if args.img:
        print(f"  Input:   {args.img}")
    if args.mask:
        print(f"  Mask:    {args.mask}")
    print(f"  Size:    {args.width}x{args.height}")
    print(f"  Steps:   {args.steps}")
    print(f"  CFG:     {args.cfg_scale}")
    if args.seed is not None:
        print(f"  Seed:    {args.seed}")
    print()

    try:
        # Load the specific model directly
        pipeline_obj = engine.model_loader.load_model(
            model_cfg.repo_id if mode in ("upscaling",) else args.model
        )

        import torch
        import time

        # Set up generator
        generator = None
        if params.seed is not None:
            generator = torch.Generator(device="cpu").manual_seed(params.seed)

        # Build inference kwargs based on mode
        kwargs: Dict[str, Any] = {
            "num_inference_steps": params.num_inference_steps,
            "guidance_scale": params.guidance_scale,
            "num_images_per_prompt": params.batch_size,
        }

        if mode in ("img2img", "inpainting", "upscaling"):
            kwargs["image"] = image
            if mode == "img2img":
                kwargs["strength"] = args.strength
                kwargs["prompt"] = params.prompt or ""
            elif mode == "inpainting":
                kwargs["mask_image"] = mask_image
                kwargs["prompt"] = params.prompt or ""
            elif mode == "upscaling":
                kwargs["prompt"] = params.prompt or None
        else:
            # txt2img
            kwargs["prompt"] = params.prompt
            kwargs["width"] = params.width
            kwargs["height"] = params.height

        if params.negative_prompt:
            kwargs["negative_prompt"] = params.negative_prompt
        if generator is not None:
            kwargs["generator"] = generator

        print("Running inference...")
        start = time.time()
        result = pipeline_obj(**kwargs)
        elapsed = time.time() - start

        images = result.images if hasattr(result, "images") else []
        if not images:
            print("No images were generated.")
            sys.exit(1)

        # Save images
        metadata = {
            "pipeline": mode,
            "model": args.model,
            "repo_id": model_cfg.repo_id,
            "prompt": params.prompt,
            "negative_prompt": params.negative_prompt,
            "width": params.width,
            "height": params.height,
            "steps": params.num_inference_steps,
            "guidance_scale": params.guidance_scale,
            "seed": params.seed,
            "batch_size": params.batch_size,
            "elapsed_seconds": round(elapsed, 2),
        }

        saved_paths = output_manager.save_images(images, subdir=f"{mode}/{args.model}")

        print(f"\nGenerated {len(images)} image(s) in {elapsed:.2f}s")
        for path in saved_paths:
            print(f"  Saved: {path}")

    except ImportError as e:
        print(f"Dependency error: {e}")
        print("Install GPU dependencies with: pip install -r requirements/gpu.txt")
        sys.exit(1)
    except Exception as e:
        print(f"Error during generation: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


def _detect_mode_from_args(args: argparse.Namespace) -> str:
    """Auto-detect the pipeline mode from CLI arguments.

    Args:
        args: Parsed CLI arguments.

    Returns:
        Mode string: 'img2img', 'inpainting', 'upscaling', or 'txt2img'.
    """
    if args.upscale and args.img:
        return "upscaling"
    if args.mask and args.img:
        return "inpainting"
    if args.img:
        return "img2img"
    return "txt2img"


def _handle_list(args: argparse.Namespace) -> None:
    """Handle the 'list' command."""
    from core.config import PipelineType

    registry = ModelRegistry()

    pipeline_filter = None
    if args.pipeline:
        try:
            pipeline_filter = PipelineType(args.pipeline)
        except ValueError:
            print(f"Unknown pipeline type: {args.pipeline}")
            print(f"Available: {', '.join(p.value for p in PipelineType)}")
            sys.exit(1)

    models = registry.list_models(pipeline_type=pipeline_filter)

    if not models:
        print("No models found.")
        return

    # Group by pipeline type
    by_type: Dict[str, List[Any]] = {}
    for m in models:
        by_type.setdefault(m.pipeline_type.value, []).append(m)

    print(f"Available models ({len(models)} total):")
    print()
    for ptype, mods in sorted(by_type.items()):
        print(f"  [{ptype}]")
        for m in mods:
            default_mark = " (default)" if m.default else ""
            variant = f" [{m.variant}]" if m.variant else ""
            print(f"    {m.id}{default_mark} -> {m.repo_id}{variant}")
        print()


def _handle_info(args: argparse.Namespace) -> None:
    """Handle the 'info' command."""
    from core.config import get_default_config

    config = get_default_config()

    print("AI Studio Local - System Information")
    print("=" * 40)
    print(f"Version: {config.version}")
    print(f"App:     {config.app_name}")
    print()
    print_hardware_summary()