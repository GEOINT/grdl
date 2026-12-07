# -*- coding: utf-8 -*-
"""
Pipeline - Composable sequence of image transforms.

Chains multiple ``ImageTransform`` instances into a single callable
pipeline. The output of each transform feeds into the next. Supports
progress reporting across the full chain and preserves processor
version metadata.

Author
------
Steven Siebert

License
-------
MIT License
Copyright (c) 2024 geoint.org
See LICENSE file for full text.

Created
-------
2026-02-06

Modified
--------
2026-02-06
"""

# Standard library
import importlib
import inspect
import logging
from typing import Any, Callable, List, Optional, Sequence, TYPE_CHECKING

# Third-party
import numpy as np

# GRDL internal
from grdl.image_processing.base import ImageProcessor, ImageTransform

if TYPE_CHECKING:
    from grdl.IO.models.base import ImageMetadata

logger = logging.getLogger(__name__)


class Pipeline(ImageTransform):
    """Sequential chain of image transforms.

    Applies a sequence of ``ImageTransform`` instances in order,
    passing the output of each as the input to the next. The
    pipeline itself is an ``ImageTransform``, so it can be nested
    inside other pipelines.

    Parameters
    ----------
    steps : Sequence[ImageTransform]
        Ordered list of transforms to apply. Must contain at least
        one transform.

    Examples
    --------
    >>> from grdl.image_processing import Pipeline
    >>>
    >>> pipe = Pipeline([transform_a, transform_b, transform_c])
    >>> result = pipe.apply(image)

    With progress reporting:

    >>> result = pipe.apply(image, progress_callback=lambda f: print(f"{f:.0%}"))
    """

    __processor_version__ = '1.0.0'
    __gpu_compatible__ = False

    def __init__(self, steps: Sequence[ImageProcessor]) -> None:
        if not steps:
            raise ValueError("Pipeline requires at least one processor")
        for i, step in enumerate(steps):
            if not isinstance(step, ImageProcessor):
                raise TypeError(
                    f"Step {i} is not an ImageProcessor: {type(step).__name__}"
                )
        self._steps: List[ImageProcessor] = list(steps)

    @property
    def steps(self) -> List[ImageProcessor]:
        """The ordered list of processors in this pipeline.

        Returns
        -------
        List[ImageProcessor]
            Shallow copy of the step list.
        """
        return list(self._steps)

    def __len__(self) -> int:
        return len(self._steps)

    def __repr__(self) -> str:
        step_names = [type(s).__name__ for s in self._steps]
        return f"Pipeline({step_names})"

    def apply(self, source: np.ndarray, **kwargs: Any) -> np.ndarray:
        """Apply all transforms in sequence.

        Parameters
        ----------
        source : np.ndarray
            Input image array.
        **kwargs
            Keyword arguments forwarded to each transform's ``apply()``.
            ``progress_callback`` is intercepted and rescaled so each
            step reports its proportional share of overall progress.

        Returns
        -------
        np.ndarray
            Output after all transforms have been applied.
        """
        n = len(self._steps)
        outer_cb = kwargs.pop('progress_callback', None)

        result = source
        for i, step in enumerate(self._steps):
            logger.debug("Pipeline step %d/%d: %s", i + 1, n,
                         type(step).__qualname__)

            step_kwargs = dict(kwargs)
            if outer_cb is not None:
                base = i / n
                scale = 1.0 / n
                step_kwargs['progress_callback'] = (
                    lambda f, _b=base, _s=scale: outer_cb(_b + f * _s)
                )

            if isinstance(step, ImageTransform):
                result = step.apply(result, **step_kwargs)
            else:
                result, _ = step.execute(
                    getattr(self, "_metadata", None), result, **step_kwargs
                )

            if outer_cb is not None:
                outer_cb((i + 1) / n)

        return result

    def execute(
        self,
        metadata: 'ImageMetadata',
        source: np.ndarray,
        **kwargs: Any,
    ) -> tuple[np.ndarray, 'ImageMetadata']:
        """Execute all steps while threading updated metadata forward."""
        n = len(self._steps)
        outer_cb = kwargs.pop('progress_callback', None)

        result = source
        current_meta = metadata
        self._metadata = metadata

        for i, step in enumerate(self._steps):
            logger.debug(
                "Pipeline execute step %d/%d: %s",
                i + 1,
                n,
                type(step).__qualname__,
            )

            step_kwargs = dict(kwargs)
            if outer_cb is not None:
                base = i / n
                scale = 1.0 / n
                step_kwargs['progress_callback'] = (
                    lambda f, _b=base, _s=scale: outer_cb(_b + f * _s)
                )

            result, current_meta = step.execute(
                current_meta,
                result,
                **step_kwargs,
            )

            if outer_cb is not None:
                outer_cb((i + 1) / n)

        self._metadata = current_meta
        return result, current_meta

    def to_dict(self) -> dict[str, Any]:
        """Serialize this ``Pipeline`` into a portable dictionary representation."""
        steps_data: list[dict[str, Any]] = []
        for step in self._steps:
            cls = type(step)
            fqn = f"{cls.__module__}.{cls.__name__}"
            if isinstance(step, Pipeline):
                steps_data.append({"processor_class": fqn, "params": step.to_dict()})
                continue

            params: dict[str, Any] = {}
            spec_names = {s.name for s in getattr(cls, "__param_specs__", ())}
            try:
                sig = inspect.signature(cls.__init__)
                init_names = [
                    p.name for p in sig.parameters.values()
                    if p.name not in ("self", "args", "kwargs")
                ]
            except (ValueError, TypeError):
                init_names = []

            for pname in dict.fromkeys([*init_names, *spec_names]):
                if hasattr(step, pname):
                    val = getattr(step, pname)
                    if isinstance(val, (int, float, str, bool, type(None), list, dict)):
                        params[pname] = val

            steps_data.append({"processor_class": fqn, "params": params})

        return {
            "name": type(self).__name__,
            "version": getattr(self, "__processor_version__", "1.0.0"),
            "steps": steps_data,
        }

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        resolver: Optional[Callable[[str], type]] = None,
    ) -> "Pipeline":
        """Reconstruct a ``Pipeline`` from a dictionary produced by :meth:`to_dict`."""
        def _default_resolve(fqn: str) -> type:
            mod_path, _, attr = fqn.rpartition(".")
            if not mod_path:
                raise ImportError(f"Cannot resolve processor class '{fqn}' without module path.")
            mod = importlib.import_module(mod_path)
            return getattr(mod, attr)

        resolve_fn = resolver or _default_resolve
        steps: list[ImageProcessor] = []
        for entry in data.get("steps", []):
            proc_name = entry.get("processor_class") or entry.get("processor_name")
            if not proc_name:
                raise ValueError(f"Pipeline step entry missing 'processor_class': {entry}")
            step_cls = resolve_fn(proc_name)
            params = dict(entry.get("params") or {})
            if issubclass(step_cls, Pipeline):
                steps.append(step_cls.from_dict(params, resolver=resolve_fn))
            else:
                steps.append(step_cls(**params))
        return cls(steps)
