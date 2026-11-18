"""
Base Converter

Abstract base class for CTI data converters.
Provides common functionality and enforces consistent interface.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

from cti_pipeline.config import PipelineConfig, get_config
from cti_pipeline.graph.emitter import GraphEmitter, OutputPaths


logger = logging.getLogger(__name__)


@dataclass
class ConversionResult:
    """Result of a conversion operation."""

    source: str
    input_path: Path
    output_paths: OutputPaths
    rows_processed: int
    nodes_emitted: int
    edges_emitted: int
    kv_emitted: int
    duration_seconds: float
    timestamp: str
    success: bool = True
    error: Optional[str] = None


@dataclass
class ConverterOptions:
    """Options for converter execution."""

    max_rows: int = 100_000  # 0 = no limit
    max_tags: int = 5
    emit_mode: str = "sqlite"  # "sqlite" or "csv"
    timestamp: str = ""  # Empty = auto-generate


class BaseConverter(ABC):
    """
    Abstract base class for CTI data converters.

    Subclasses must implement:
    - source_name: Property returning the source identifier
    - default_input_path: Method returning the default input file path
    - convert: Method containing the actual conversion logic

    Example usage:
        >> converter = MalwareBazaarConverter()
        >> result = converter.run(input_path=Path("dump.csv"))
        >> print(f"Processed {result.rows_processed} rows")
    """

    def __init__(self, config: Optional[PipelineConfig] = None):
        """
        Initialize the converter.

        Args:
            config: Pipeline configuration. Uses global config if not provided.
        """
        self.config = config or get_config()

    @property
    @abstractmethod
    def source_name(self) -> str:
        """Return the source identifier (e.g., 'malwarebazaar', 'threatfox')."""
        pass

    @abstractmethod
    def default_input_path(self) -> Path:
        """Return the default input file path for this converter."""
        pass

    @abstractmethod
    def convert(
        self,
        input_path: Path,
        emitter: GraphEmitter,
        options: ConverterOptions
    ) -> int:
        """
        Convert the input file to graph format.

        Args:
            input_path: Path to input file
            emitter: GraphEmitter to emit nodes/edges/kv to
            options: Conversion options

        Returns:
            Number of rows processed
        """
        pass

    def get_output_dir(self) -> Path:
        """Get the output directory for this converter."""
        return self.config.paths.source_processed_dir(self.source_name)

    def run(
        self,
        input_path: Optional[Path] = None,
        output_dir: Optional[Path] = None,
        options: Optional[ConverterOptions] = None,
    ) -> ConversionResult:
        """
        Run the converter.

        Args:
            input_path: Input file path. Uses default if not provided.
            output_dir: Output directory. Uses config default if not provided.
            options: Conversion options. Uses defaults if not provided.

        Returns:
            ConversionResult with details about the conversion
        """
        options = options or ConverterOptions()
        input_path = input_path or self.default_input_path()
        output_dir = output_dir or self.get_output_dir()

        # Generate timestamp
        ts = options.timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")

        logger.info(f"Starting {self.source_name} conversion")
        logger.info(f"  Input: {input_path}")
        logger.info(f"  Output: {output_dir}")
        logger.info(f"  Mode: {options.emit_mode}")

        # Validate input
        if not input_path.exists():
            error_msg = f"Input file not found: {input_path}"
            logger.error(error_msg)
            return ConversionResult(
                source=self.source_name,
                input_path=input_path,
                output_paths=OutputPaths(
                    base_dir=output_dir,
                    nodes=output_dir / f"{self.source_name}_nodes_{ts}.csv",
                    edges=output_dir / f"{self.source_name}_edges_{ts}.csv",
                    kv=output_dir / f"{self.source_name}_node_kv_{ts}.csv",
                ),
                rows_processed=0,
                nodes_emitted=0,
                edges_emitted=0,
                kv_emitted=0,
                duration_seconds=0,
                timestamp=ts,
                success=False,
                error=error_msg,
            )

        # Create emitter
        emitter = GraphEmitter(
            outdir=output_dir,
            prefix=self.source_name,
            source=self.source_name,
            ts=ts,
            mode=options.emit_mode,
            commit_every=self.config.converter.sqlite_commit_every,
            batch_size=self.config.converter.sqlite_batch_size,
            cache_size_kb=self.config.converter.sqlite_cache_size_kb,
        )

        # Run conversion
        start_time = datetime.now()
        try:
            rows_processed = self.convert(input_path, emitter, options)
            success = True
            error = None
        except Exception as e:
            logger.exception(f"Conversion failed: {e}")
            rows_processed = 0
            success = False
            error = str(e)

        # Close emitter and get stats
        output_paths = emitter.close()
        stats = emitter.get_stats()
        duration = (datetime.now() - start_time).total_seconds()

        result = ConversionResult(
            source=self.source_name,
            input_path=input_path,
            output_paths=output_paths,
            rows_processed=rows_processed,
            nodes_emitted=stats["total_nodes"],
            edges_emitted=stats["total_edges"],
            kv_emitted=stats["total_kv"],
            duration_seconds=duration,
            timestamp=ts,
            success=success,
            error=error,
        )

        if success:
            logger.info(f"Conversion complete:")
            logger.info(f"  Rows processed: {result.rows_processed:,}")
            logger.info(f"  Nodes: {result.nodes_emitted:,}")
            logger.info(f"  Edges: {result.edges_emitted:,}")
            logger.info(f"  KV: {result.kv_emitted:,}")
            logger.info(f"  Duration: {result.duration_seconds:.2f}s")

        return result

