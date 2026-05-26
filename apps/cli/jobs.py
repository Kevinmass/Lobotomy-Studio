"""
CLI commands for job management in AI Studio Local.

Provides `ai-studio jobs` subcommands for listing, viewing status,
and cancelling generation jobs.
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime
from typing import Any, Dict, List, Optional

from core.config import get_default_config
from core.scheduler.job import Job, JobStatus
from core.scheduler.queue import JobQueue
from core.storage.db import DatabaseManager

logger = logging.getLogger(__name__)


STATUS_ICONS = {
    JobStatus.PENDING: "⏳",
    JobStatus.QUEUED: "📋",
    JobStatus.RUNNING: "🔄",
    JobStatus.COMPLETED: "✅",
    JobStatus.FAILED: "❌",
    JobStatus.CANCELLED: "🚫",
}


def setup_jobs_subparser(subparsers: argparse._SubParsersAction) -> None:
    """Add the 'jobs' subparser with its subcommands.

    Args:
        subparsers: The argparse subparsers group from the main parser.
    """
    jobs_parser = subparsers.add_parser(
        "jobs",
        help="Manage generation jobs",
        description="List, view, and manage generation jobs in the queue",
    )
    jobs_subparsers = jobs_parser.add_subparsers(
        dest="jobs_command",
        help="Available job commands",
    )

    # -- jobs list --------------------------
    list_parser = jobs_subparsers.add_parser(
        "list",
        help="List all jobs",
        description="Show all jobs with their current status",
    )
    list_parser.add_argument(
        "--status", "-s",
        type=str,
        default=None,
        choices=[s.value for s in JobStatus],
        help="Filter by job status",
    )
    list_parser.add_argument(
        "--limit", "-l",
        type=int,
        default=20,
        help="Maximum number of jobs to show (default: 20)",
    )
    list_parser.add_argument(
        "--offset", "-o",
        type=int,
        default=0,
        help="Number of jobs to skip (default: 0)",
    )

    # -- jobs status ------------------------
    status_parser = jobs_subparsers.add_parser(
        "status",
        help="Show job details",
        description="Show detailed information about a specific job",
    )
    status_parser.add_argument(
        "job_id",
        type=str,
        help="Job ID (full UUID or short ID)",
    )

    # -- jobs cancel ------------------------
    cancel_parser = jobs_subparsers.add_parser(
        "cancel",
        help="Cancel a job",
        description="Cancel a pending or queued job",
    )
    cancel_parser.add_argument(
        "job_id",
        type=str,
        help="Job ID (full UUID or short ID)",
    )

    # -- jobs history -----------------------
    history_parser = jobs_subparsers.add_parser(
        "history",
        help="Show job history from database",
        description="Show completed/failed jobs from database history",
    )
    history_parser.add_argument(
        "--limit", "-l",
        type=int,
        default=20,
        help="Maximum number of jobs to show (default: 20)",
    )


def handle_jobs_command(
    args: argparse.Namespace,
    job_queue: JobQueue,
    db: DatabaseManager,
) -> None:
    """Dispatch job commands to their handlers.

    Args:
        args: Parsed CLI arguments.
        job_queue: The active job queue.
        db: Database manager instance.
    """
    command_router = {
        "list": _handle_jobs_list,
        "status": _handle_jobs_status,
        "cancel": _handle_jobs_cancel,
        "history": _handle_jobs_history,
    }

    handler = command_router.get(args.jobs_command)
    if handler:
        handler(args, job_queue, db)
    else:
        print("Unknown jobs command. Use 'ai-studio jobs --help' for usage.")
        sys.exit(1)


def _handle_jobs_list(
    args: argparse.Namespace,
    job_queue: JobQueue,
    db: DatabaseManager,
) -> None:
    """List current jobs in the queue."""
    status_filter = None
    if args.status:
        status_filter = JobStatus(args.status)

    jobs = job_queue.list_jobs(
        status_filter=status_filter,
        limit=args.limit,
        offset=args.offset,
    )

    if not jobs:
        print("No jobs found.")
        return

    print(f"Jobs ({len(jobs)} total):")
    print()
    print(f"  {'ID':<12} {'Status':<12} {'Pipeline':<14} {'Prompt':<40} {'Created':<20}")
    print(f"  {'-'*12} {'-'*12} {'-'*14} {'-'*40} {'-'*20}")

    for job in jobs:
        icon = STATUS_ICONS.get(job.status, "❓")
        prompt_short = job.prompt[:37] + "..." if len(job.prompt) > 40 else job.prompt
        created = job.created_at.strftime("%Y-%m-%d %H:%M") if hasattr(job.created_at, 'strftime') else str(job.created_at)[:16]

        print(
            f"  {icon} {job.short_id:<9} "
            f"{job.status.value:<12} "
            f"{job.pipeline_type:<14} "
            f"{prompt_short:<40} "
            f"{created}"
        )


def _handle_jobs_status(
    args: argparse.Namespace,
    job_queue: JobQueue,
    db: DatabaseManager,
) -> None:
    """Show detailed status for a specific job."""
    try:
        # Try in-memory queue first
        job = job_queue.get_job(args.job_id)
        _print_job_details(job)
    except Exception:
        # Fall back to database
        try:
            record = db.get_job(args.job_id)
            if record is None:
                print(f"Job '{args.job_id}' not found.")
                sys.exit(1)
            _print_job_record_details(record)
        except Exception as e:
            print(f"Error: {e}")
            sys.exit(1)


def _handle_jobs_cancel(
    args: argparse.Namespace,
    job_queue: JobQueue,
    db: DatabaseManager,
) -> None:
    """Cancel a pending or queued job."""
    try:
        job = job_queue.cancel_job(args.job_id)
        print(f"✅ Job {job.short_id} cancelled successfully.")
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


def _handle_jobs_history(
    args: argparse.Namespace,
    job_queue: JobQueue,
    db: DatabaseManager,
) -> None:
    """Show job history from the database."""
    records = db.list_jobs(limit=args.limit)

    if not records:
        print("No job history found.")
        return

    print(f"Job History ({len(records)} records):")
    print()
    print(f"  {'ID':<12} {'Status':<12} {'Prompt':<40} {'Created':<20} {'Elapsed':<10}")
    print(f"  {'-'*12} {'-'*12} {'-'*40} {'-'*20} {'-'*10}")

    for record in records:
        icon = STATUS_ICONS.get(JobStatus(record.status), "❓")
        prompt_short = record.prompt[:37] + "..." if len(record.prompt) > 40 else record.prompt
        created = record.created_at[:16] if record.created_at else "N/A"
        elapsed = f"{record.elapsed_seconds:.2f}s" if record.elapsed_seconds is not None else "N/A"

        print(
            f"  {icon} {record.id[:8]:<9} "
            f"{record.status:<12} "
            f"{prompt_short:<40} "
            f"{created:<20} "
            f"{elapsed:<10}"
        )


def _print_job_details(job: Job) -> None:
    """Print detailed information about a job.

    Args:
        job: The job to display.
    """
    icon = STATUS_ICONS.get(job.status, "❓")
    print(f"\n{icon} Job {job.short_id}")
    print(f"{'='*50}")
    print(f"  ID:           {job.id}")
    print(f"  Status:       {job.status.value}")
    print(f"  Pipeline:     {job.pipeline_type}")
    print(f"  Model:        {job.model_id}")
    print(f"  Prompt:       {job.prompt}")
    if job.negative_prompt:
        print(f"  Neg prompt:   {job.negative_prompt}")
    print(f"  Size:         {job.width}x{job.height}")
    print(f"  Steps:        {job.num_inference_steps}")
    print(f"  CFG Scale:    {job.guidance_scale}")
    print(f"  Batch Size:   {job.batch_size}")
    if job.seed is not None:
        print(f"  Seed:         {job.seed}")
    print(f"  Priority:     {job.priority}")
    print(f"  Max retries:  {job.max_retries}")
    print(f"  Created:      {job.created_at}")
    if job.started_at:
        print(f"  Started:      {job.started_at}")
    if job.completed_at:
        print(f"  Completed:    {job.completed_at}")
    elapsed = job.elapsed_seconds
    if elapsed is not None:
        print(f"  Elapsed:      {elapsed:.2f}s")
    if job.error:
        print(f"  Error:        {job.error}")


def _print_job_record_details(record: Any) -> None:
    """Print detailed information from a database record.

    Args:
        record: A JobRecord from the database.
    """
    icon = STATUS_ICONS.get(JobStatus(record.status), "❓")
    print(f"\n{icon} Job {record.id[:8]}")
    print(f"{'='*50}")
    print(f"  ID:           {record.id}")
    print(f"  Status:       {record.status}")
    print(f"  Pipeline:     {record.pipeline_type}")
    print(f"  Model:        {record.model_id}")
    print(f"  Prompt:       {record.prompt}")
    if record.negative_prompt:
        print(f"  Neg prompt:   {record.negative_prompt}")
    print(f"  Size:         {record.width}x{record.height}")
    print(f"  Steps:        {record.num_inference_steps}")
    print(f"  CFG Scale:    {record.guidance_scale}")
    if record.seed is not None:
        print(f"  Seed:         {record.seed}")
    print(f"  Created:      {record.created_at}")
    if record.started_at:
        print(f"  Started:      {record.started_at}")
    if record.completed_at:
        print(f"  Completed:    {record.completed_at}")
    if record.elapsed_seconds is not None:
        print(f"  Elapsed:      {record.elapsed_seconds:.2f}s")
    if record.error:
        print(f"  Error:        {record.error}")