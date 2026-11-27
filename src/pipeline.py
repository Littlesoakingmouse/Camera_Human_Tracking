"""Three-pass orchestration for offline multi-camera person tracking."""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from itertools import combinations, islice
from pathlib import Path
from typing import Any, Iterable, Iterator, TypeVar

import cv2
import numpy as np
import pandas as pd

from .detector_tracker import DetectorTracker, TrackObservation
from .global_association import AgglomerativeGlobalTracker
from .global_tracker import GlobalAssignment, GlobalTracker
from .intra_camera_matcher import (
    IntraCameraAssignment,
    IntraCameraMatcher,
    bbox_iou,
)
from .matcher import CrossCameraMatcher, similarity_dataframe
from .reid import ReIDModel
from .track_database import (
    LocalTrack,
    ObservationKey,
    SegmentKey,
    TrackDatabase,
    TrackSegment,
)
from .track_segmenter import SegmentationResult, TrackSegmenter
from .utils.common import ProjectError, project_path
from .utils.video import VideoReader, create_video_writer, prefetch
from .visualizer import Visualizer

T = TypeVar("T")


def batched(items: Iterable[T], size: int) -> Iterator[list[T]]:
    iterator = iter(items)
    while batch := list(islice(iterator, size)):
        yield batch


def crop_quality(observations: list[TrackObservation], width: int, height: int,
                 max_occlusion: float, border_margin: int) -> list[tuple[float, bool]]:
    """Return ``(occlusion, reliable)`` for each box in one frame.

    Occlusion is the fraction of a box covered by another box whose bottom edge is
    lower in the image; with a ground-level camera that person stands in front.
    Occluded or border-cut crops mix in background/other people and corrupt Re-ID.
    """
    qualities: list[tuple[float, bool]] = []
    for observation in observations:
        x1, y1, x2, y2 = observation.bbox
        area = max(1, (x2 - x1) * (y2 - y1))
        occlusion = 0.0
        for other in observations:
            if other is observation or other.bbox[3] < y2:
                continue
            overlap_w = min(x2, other.bbox[2]) - max(x1, other.bbox[0])
            overlap_h = min(y2, other.bbox[3]) - max(y1, other.bbox[1])
            if overlap_w > 0 and overlap_h > 0:
                occlusion = max(occlusion, overlap_w * overlap_h / area)
        truncated = (x1 <= border_margin or y1 <= border_margin or
                     x2 >= width - border_margin or y2 >= height - border_margin)
        qualities.append((occlusion, occlusion <= max_occlusion and not truncated))
    return qualities


@dataclass(frozen=True)
class PipelineSummary:
    local_tracks_by_camera: dict[str, int]
    camera_persons_by_camera: dict[str, int]
    intra_camera_matches: int
    global_persons: int
    cross_camera_matches: int
    output_directory: Path
    stage_seconds: dict[str, float]


class MultiCameraTrackingPipeline:
    """Run local tracking, track repair, cross-camera matching, and replay."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.output_dir = project_path(config, config["output"]["output_directory"])
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.reid = ReIDModel(config)
        self.detector_tracker = DetectorTracker(config, self.reid)
        print(f"Using device: detector={self.detector_tracker.device}, reid={self.reid.device}")
        self.database = TrackDatabase()
        self.observations: dict[str, dict[int, list[TrackObservation]]] = {}
        self.camera_configs = self._camera_configs()
        self.frame_diagnostics: list[dict[str, Any]] = []
        self.stage_seconds: dict[str, float] = {}

    def _camera_configs(self) -> list[dict[str, Any]]:
        cameras: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for entry in self.config["video"].values():
            if not isinstance(entry, dict) or "id" not in entry or "path" not in entry:
                raise ProjectError("Each video entry must contain id and path.")
            camera = dict(entry)
            camera["id"] = str(camera["id"])
            if camera["id"] in seen_ids:
                raise ProjectError(f"Duplicate camera id in configuration: {camera['id']}")
            seen_ids.add(camera["id"])
            camera["resolved_path"] = project_path(self.config, camera["path"])
            camera["time_offset_seconds"] = float(camera.get("time_offset_seconds", 0.0))
            cameras.append(camera)
        if len(cameras) < 2:
            raise ProjectError("At least two cameras must be configured under video.")
        return cameras

    def _save_crop(self, camera_id: str, track_id: int, frame_index: int,
                   crop: np.ndarray) -> None:
        path = (self.output_dir / "crops" / camera_id / f"track_{track_id:04d}" /
                f"frame_{frame_index:06d}.jpg")
        path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(path), crop):
            logging.warning("Could not save crop: %s", path)

    def _record_remaining_overlaps(self, observations: list[TrackObservation]) -> None:
        threshold = float(
            self.config.get("intra_camera", {}).get("duplicate_iou_threshold", 0.60)
        )
        for a, b in combinations(observations, 2):
            overlap = bbox_iou(a.bbox, b.bbox)
            if overlap < threshold:
                continue
            self.frame_diagnostics.append({
                "event_type": "post_nms_overlap",
                "camera_id": a.camera_id,
                "local_track_id": a.local_track_id,
                "segment_index": np.nan,
                "other_local_track_id": b.local_track_id,
                "other_segment_index": np.nan,
                "frame_index": a.frame_index,
                "accepted": False,
                "reason": "two_tracked_boxes_still_overlap_after_nms",
                "appearance_similarity": np.nan,
                "overlap_frames": 1,
                "overlap_ratio": np.nan,
                "median_iou": overlap,
                "duplicate_frame_ratio": 1.0,
                "median_center_distance_ratio": np.nan,
                "window_similarity": np.nan,
            })

    def _process_camera(self, camera: dict[str, Any]) -> None:
        camera_id = camera["id"]
        offset = camera["time_offset_seconds"]
        reid_cfg = self.config["reid"]
        sample_interval = int(reid_cfg.get("sample_interval", 5))
        min_width = int(reid_cfg["min_crop_width"])
        min_height = int(reid_cfg["min_crop_height"])
        max_occlusion = float(reid_cfg.get("max_occlusion", 0.30))
        border_margin = int(reid_cfg.get("border_margin", 2))
        save_crops = bool(self.config["output"].get("save_crops", False))
        if sample_interval <= 0:
            raise ProjectError("reid.sample_interval must be greater than zero.")
        if min_width <= 0 or min_height <= 0:
            raise ProjectError("Minimum crop dimensions must be greater than zero.")

        self.detector_tracker.reset()
        batch_size = self.detector_tracker.batch_size
        frame_records: dict[int, list[TrackObservation]] = {}
        with VideoReader(camera["resolved_path"]) as reader:
            fps = reader.metadata.fps
            # v3.0: a rate in samples per second gives the same Re-ID density at any FPS
            # (sample_interval=5 is 5 samples/s at 25 FPS but one per 2.5 s at 2 FPS).
            if reid_cfg.get("samples_per_second"):
                sample_interval = max(1, round(fps / float(reid_cfg["samples_per_second"])))
            total = reader.metadata.frame_count
            next_log = 250
            with closing(prefetch(reader, 4 * batch_size)) as frames:
                for batch in batched(frames, batch_size):
                    indices = [frame_index for frame_index, _ in batch]
                    images = [frame for _, frame in batch]
                    per_frame = self.detector_tracker.track_batch(
                        images, camera_id, indices, [i / fps + offset for i in indices]
                    )
                    # Crops of the whole batch go through OSNet in one forward pass.
                    pending: list[tuple[TrackObservation, np.ndarray, float, bool]] = []
                    for frame_index, frame, observations in zip(indices, images, per_frame):
                        if not observations:
                            continue
                        frame_records[frame_index] = observations
                        self._record_remaining_overlaps(observations)
                        for observation in observations:
                            self.database.update(observation)
                        if frame_index % sample_interval != 0:
                            continue
                        height, width = frame.shape[:2]
                        qualities = crop_quality(
                            observations, width, height, max_occlusion, border_margin
                        )
                        for observation, (occlusion, reliable) in zip(observations, qualities):
                            x1, y1, x2, y2 = observation.bbox
                            if x2 - x1 < min_width or y2 - y1 < min_height:
                                continue
                            if observation.embedding is not None:
                                # BoT-SORT already ran OSNet on this detection.
                                self.database.add_embedding(
                                    (camera_id, observation.local_track_id), observation,
                                    observation.embedding, occlusion, reliable,
                                )
                                continue
                            crop = frame[y1:y2, x1:x2]
                            if crop.size == 0:
                                continue
                            pending.append((observation, crop, occlusion, reliable))
                            if save_crops:
                                self._save_crop(
                                    camera_id, observation.local_track_id, frame_index, crop
                                )
                    for observation in self.detector_tracker.drain_backfilled():
                        frame_records.setdefault(observation.frame_index, []).append(observation)
                        self.database.update(observation)
                    if pending:
                        embeddings = self.reid.extract_embeddings(
                            [crop for _, crop, _, _ in pending]
                        )
                        for (observation, _, occlusion, reliable), embedding in zip(
                            pending, embeddings
                        ):
                            self.database.add_embedding(
                                (camera_id, observation.local_track_id), observation,
                                embedding, occlusion, reliable,
                            )
                    if indices[-1] >= next_log:
                        suffix = f"/{total}" if total > 0 else ""
                        logging.info("%s: processed %d%s frames", camera_id, indices[-1], suffix)
                        next_log += 250
        self.observations[camera_id] = frame_records

    def _save_local_tracks(self, tracks: list[LocalTrack]) -> None:
        columns = ["camera_id", "local_track_id", "start_frame", "end_frame",
                   "start_time", "end_time", "num_frames", "num_embeddings"]
        rows = [{
            "camera_id": track.camera_id,
            "local_track_id": track.local_track_id,
            "start_frame": track.start_frame,
            "end_frame": track.end_frame,
            "start_time": track.start_time,
            "end_time": track.end_time,
            "num_frames": track.num_frames,
            "num_embeddings": track.num_embeddings,
        } for track in tracks]
        pd.DataFrame(rows, columns=columns).to_csv(
            self.output_dir / "local_tracks.csv", index=False
        )

    def _save_track_segments(self, segmentation: SegmentationResult,
                             stitching: IntraCameraAssignment) -> None:
        columns = ["camera_id", "camera_person_id", "local_track_id", "segment_index",
                   "start_frame", "end_frame", "start_time", "end_time", "num_frames",
                   "num_embeddings", "retained_embeddings", "descriptor_quality",
                   "split_reason", "intra_camera_similarity"]
        rows = [{
            "camera_id": segment.camera_id,
            "camera_person_id": stitching.key_to_camera_id[segment.key],
            "local_track_id": segment.local_track_id,
            "segment_index": segment.segment_index,
            "start_frame": segment.start_frame,
            "end_frame": segment.end_frame,
            "start_time": segment.start_time,
            "end_time": segment.end_time,
            "num_frames": segment.num_frames,
            "num_embeddings": segment.num_embeddings,
            "retained_embeddings": segment.retained_embeddings,
            "descriptor_quality": segment.descriptor_quality,
            "split_reason": segment.split_reason,
            "intra_camera_similarity": stitching.similarity_by_track.get(
                segment.key, np.nan
            ),
        } for segment in segmentation.segments]
        pd.DataFrame(rows, columns=columns).to_csv(
            self.output_dir / "track_segments.csv", index=False
        )

    def _save_camera_tracks(self, stitching: IntraCameraAssignment) -> None:
        columns = ["camera_id", "camera_person_id", "source_segments", "num_segments",
                   "start_frame", "end_frame", "start_time", "end_time", "num_frames",
                   "num_embeddings"]
        rows = []
        for track in stitching.camera_tracks:
            member_keys = stitching.groups[track.key]
            rows.append({
                "camera_id": track.camera_id,
                "camera_person_id": track.local_track_id,
                "source_segments": "|".join(
                    f"L{key[1]}:S{key[2]}" for key in member_keys
                ),
                "num_segments": len(member_keys),
                "start_frame": track.start_frame,
                "end_frame": track.end_frame,
                "start_time": track.start_time,
                "end_time": track.end_time,
                "num_frames": track.num_frames,
                "num_embeddings": track.num_embeddings,
            })
        pd.DataFrame(rows, columns=columns).to_csv(
            self.output_dir / "camera_tracks.csv", index=False
        )

    def _save_intra_camera_matches(self, stitching: IntraCameraAssignment) -> None:
        columns = ["camera_id", "camera_person_id", "previous_local_track_id",
                   "previous_segment_index", "next_local_track_id", "next_segment_index",
                   "match_type", "appearance_similarity", "time_gap_seconds",
                   "overlap_frames", "overlap_ratio", "median_iou",
                   "duplicate_frame_ratio", "median_center_distance_ratio", "score"]
        rows = [{
            "camera_id": match.previous_track[0],
            "camera_person_id": stitching.key_to_camera_id[match.previous_track],
            "previous_local_track_id": match.previous_track[1],
            "previous_segment_index": match.previous_track[2],
            "next_local_track_id": match.next_track[1],
            "next_segment_index": match.next_track[2],
            "match_type": match.match_type,
            "appearance_similarity": match.appearance_similarity,
            "time_gap_seconds": match.time_gap_seconds,
            "overlap_frames": match.overlap_frames,
            "overlap_ratio": match.overlap_ratio,
            "median_iou": match.median_iou,
            "duplicate_frame_ratio": match.duplicate_frame_ratio,
            "median_center_distance_ratio": match.median_center_distance_ratio,
            "score": match.score,
        } for match in stitching.accepted_matches]
        pd.DataFrame(rows, columns=columns).sort_values(
            ["camera_id", "camera_person_id", "previous_local_track_id",
             "previous_segment_index"]
        ).to_csv(self.output_dir / "intra_camera_matches.csv", index=False)

    def _save_global_tracks(self, segments: list[TrackSegment],
                            stitching: IntraCameraAssignment,
                            assignment: GlobalAssignment) -> None:
        columns = ["global_id", "camera_id", "camera_person_id", "local_track_id",
                   "segment_index", "start_frame", "end_frame", "start_time", "end_time",
                   "intra_camera_similarity", "similarity_to_match"]
        rows = []
        for segment in segments:
            camera_person_id = stitching.key_to_camera_id[segment.key]
            camera_key = segment.camera_id, camera_person_id
            rows.append({
                "global_id": assignment.key_to_global_id[camera_key],
                "camera_id": segment.camera_id,
                "camera_person_id": camera_person_id,
                "local_track_id": segment.local_track_id,
                "segment_index": segment.segment_index,
                "start_frame": segment.start_frame,
                "end_frame": segment.end_frame,
                "start_time": segment.start_time,
                "end_time": segment.end_time,
                "intra_camera_similarity": stitching.similarity_by_track.get(
                    segment.key, np.nan
                ),
                "similarity_to_match": assignment.similarity_by_track.get(
                    camera_key, np.nan
                ),
            })
        pd.DataFrame(rows, columns=columns).sort_values(
            ["global_id", "camera_id", "camera_person_id", "start_frame",
             "local_track_id", "segment_index"]
        ).to_csv(self.output_dir / "global_tracks.csv", index=False)

    def _save_diagnostics(self, segmentation: SegmentationResult,
                          stitching: IntraCameraAssignment) -> None:
        rows = list(self.frame_diagnostics)
        for event in segmentation.split_events:
            rows.append({
                "event_type": "track_split",
                "camera_id": event.camera_id,
                "local_track_id": event.local_track_id,
                "segment_index": event.left_segment_index,
                "other_local_track_id": event.local_track_id,
                "other_segment_index": event.right_segment_index,
                "frame_index": event.boundary_frame,
                "accepted": True,
                "reason": event.reason,
                "appearance_similarity": np.nan,
                "overlap_frames": 0,
                "overlap_ratio": 0.0,
                "median_iou": np.nan,
                "duplicate_frame_ratio": np.nan,
                "median_center_distance_ratio": np.nan,
                "window_similarity": event.window_similarity,
            })
        for decision in stitching.decisions:
            rows.append({
                "event_type": "intra_camera_decision",
                "camera_id": decision.previous_track[0],
                "local_track_id": decision.previous_track[1],
                "segment_index": decision.previous_track[2],
                "other_local_track_id": decision.next_track[1],
                "other_segment_index": decision.next_track[2],
                "frame_index": np.nan,
                "accepted": decision.accepted,
                "reason": decision.reason,
                "appearance_similarity": decision.appearance_similarity,
                "overlap_frames": decision.overlap_frames,
                "overlap_ratio": decision.overlap_ratio,
                "median_iou": decision.median_iou,
                "duplicate_frame_ratio": decision.duplicate_frame_ratio,
                "median_center_distance_ratio": decision.median_center_distance_ratio,
                "window_similarity": np.nan,
            })
        columns = ["event_type", "camera_id", "local_track_id", "segment_index",
                   "other_local_track_id", "other_segment_index", "frame_index",
                   "accepted", "reason", "appearance_similarity", "overlap_frames",
                   "overlap_ratio", "median_iou", "duplicate_frame_ratio",
                   "median_center_distance_ratio", "window_similarity"]
        pd.DataFrame(rows, columns=columns).to_csv(
            self.output_dir / "tracking_diagnostics.csv", index=False
        )

    @staticmethod
    def _identity_maps(segmentation: SegmentationResult,
                       stitching: IntraCameraAssignment,
                       assignment: GlobalAssignment) -> tuple[
                           dict[ObservationKey, int], dict[ObservationKey, int]
                       ]:
        camera_ids: dict[ObservationKey, int] = {}
        global_ids: dict[ObservationKey, int] = {}
        for observation_key, segment_key in segmentation.frame_to_segment.items():
            camera_person_id = stitching.key_to_camera_id[segment_key]
            camera_ids[observation_key] = camera_person_id
            global_ids[observation_key] = assignment.key_to_global_id[
                (segment_key[0], camera_person_id)
            ]
        return camera_ids, global_ids

    @staticmethod
    def _deduplicate_frame(observations: list[TrackObservation],
                           camera_ids: dict[ObservationKey, int]) -> list[TrackObservation]:
        best_by_camera_person: dict[int | tuple[str, int], TrackObservation] = {}
        for observation in observations:
            key = observation.camera_id, observation.local_track_id, observation.frame_index
            group_key: int | tuple[str, int] = camera_ids.get(
                key, (observation.camera_id, observation.local_track_id)
            )
            current = best_by_camera_person.get(group_key)
            if current is None or observation.confidence > current.confidence:
                best_by_camera_person[group_key] = observation
        return sorted(
            best_by_camera_person.values(), key=lambda item: item.local_track_id
        )

    def _render_camera(self, camera: dict[str, Any],
                       global_ids: dict[ObservationKey, int],
                       camera_ids: dict[ObservationKey, int]) -> None:
        output_cfg = self.config["output"]
        save_global = bool(output_cfg.get("save_global_tracking_video", True))
        save_local = bool(output_cfg.get("save_local_tracking_video", False))
        if not save_global and not save_local:
            return
        camera_id = camera["id"]
        visualizer = Visualizer(
            bool(output_cfg.get("show_local_id", True)),
            bool(output_cfg.get("show_confidence", False)),
            bool(output_cfg.get("show_camera_id", True)),
        )
        codec = str(output_cfg.get("codec", "mp4v"))
        with VideoReader(camera["resolved_path"]) as reader, \
                closing(prefetch(reader, 16)) as frames:
            global_writer = create_video_writer(
                self.output_dir / "videos" / f"{camera_id}_global_tracking.mp4",
                reader.metadata, codec
            ) if save_global else None
            local_writer = create_video_writer(
                self.output_dir / "videos" / f"{camera_id}_local_tracking.mp4",
                reader.metadata, codec
            ) if save_local else None
            try:
                for frame_index, frame in frames:
                    raw = self.observations[camera_id].get(frame_index, [])
                    observations = self._deduplicate_frame(raw, camera_ids)
                    if global_writer is not None:
                        global_writer.write(visualizer.draw(
                            frame.copy(), observations, global_ids, camera_ids
                        ))
                    if local_writer is not None:
                        local_writer.write(visualizer.draw(
                            frame.copy(), observations, camera_ids=camera_ids
                        ))
            finally:
                if global_writer is not None:
                    global_writer.release()
                if local_writer is not None:
                    local_writer.release()

    def _filter_camera_tracks(self, camera_tracks: list[LocalTrack]) -> list[LocalTrack]:
        """Keep camera identities long enough to be a real person.

        Very short CIDs are mostly false detections or fragments without any
        Re-ID sample; they cannot be matched across cameras and only add false
        identities. Filtered CIDs get global id 0 and are not drawn or exported.
        """
        cfg = self.config.get("postprocess", {})
        min_frames = int(cfg.get("min_camera_track_frames", 0))
        min_embeddings = int(cfg.get("min_camera_track_embeddings", 0))
        kept = [
            track for track in camera_tracks
            if track.num_frames >= min_frames and track.num_embeddings >= min_embeddings
        ]
        self.filtered_camera_tracks = len(camera_tracks) - len(kept)
        return kept

    def _associate(self, tracks: list[LocalTrack],
                   matching_cfg: dict[str, Any], pair_prior=None) -> GlobalAssignment:
        method = str(matching_cfg.get("method", "hungarian"))
        if method == "agglomerative":
            return AgglomerativeGlobalTracker(
                float(matching_cfg["similarity_threshold"]),
                float(matching_cfg["max_time_gap_seconds"]),
                bool(matching_cfg["use_time_constraint"]),
                str(matching_cfg.get("similarity_mode", "set_topk")),
                float(matching_cfg.get("top_fraction", 0.25)),
                float(matching_cfg.get("camera_debias", 0.0)),
                pair_prior,
                str(matching_cfg.get("same_camera", "forbid")),
            ).assign(tracks)
        if method != "hungarian":
            raise ProjectError(f"Unknown matching.method: {method}")
        matcher = CrossCameraMatcher(
            float(matching_cfg["similarity_threshold"]),
            float(matching_cfg["max_time_gap_seconds"]),
            bool(matching_cfg["use_time_constraint"]),
        )
        return GlobalTracker().assign(tracks, matcher.match_all(tracks))

    def _camera_network(self):
        """v4.0: shared clock and floor plan, when a building map is configured."""
        cfg = self.config.get("camera_network", {})
        if not cfg.get("enabled", False) or not cfg.get("building_path"):
            return None
        from .camera_network import load_network

        sizes = {}
        for camera in self.camera_configs:
            capture = cv2.VideoCapture(str(camera["resolved_path"]))
            sizes[camera["id"]] = (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                                   int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            capture.release()
        network = load_network(project_path(self.config, cfg["building_path"]), sizes, cfg)
        missing = [c["id"] for c in self.camera_configs if not network.has_clock(c["id"])]
        if missing:
            logging.warning("camera_network: no recording clock for %s; their times "
                            "stay on the video clock", missing)
        return network

    def _save_network(self, network) -> None:
        if network.quality is not None:
            network.quality.to_csv(self.output_dir / "camera_network.csv", index=False)
        last = getattr(network, "last", None)
        if last is not None:
            self.last_pair_prior = last

    @staticmethod
    def _with_unassigned(assignment: GlobalAssignment,
                         camera_tracks: list[LocalTrack]) -> GlobalAssignment:
        key_to_global = dict(assignment.key_to_global_id)
        for track in camera_tracks:
            key_to_global.setdefault(track.key, 0)
        return GlobalAssignment(key_to_global, assignment.global_tracks,
                                assignment.similarity_by_track, assignment.accepted_matches)

    def _save_frame_tracks(self, global_ids: dict[ObservationKey, int],
                           camera_ids: dict[ObservationKey, int]) -> None:
        """One row per drawn box: the exact identities shown in the replay videos."""
        rows = []
        for camera_id, frames in self.observations.items():
            for frame_index, raw in frames.items():
                for obs in self._deduplicate_frame(raw, camera_ids):
                    key = camera_id, obs.local_track_id, frame_index
                    global_id = global_ids.get(key, 0)
                    if global_id == 0:
                        continue
                    x1, y1, x2, y2 = obs.bbox
                    rows.append((camera_id, frame_index, global_id, camera_ids.get(key, 0),
                                 obs.local_track_id, x1, y1, x2 - x1, y2 - y1, obs.confidence))
        pd.DataFrame(rows, columns=[
            "camera_id", "frame_index", "global_id", "camera_person_id", "local_track_id",
            "x", "y", "w", "h", "confidence",
        ]).sort_values(["camera_id", "frame_index", "global_id"]).to_csv(
            self.output_dir / "frame_tracks.csv", index=False
        )

    def _save_run_info(self) -> None:
        """Config snapshot, code version and timings, so every output is reproducible."""
        import json
        import subprocess

        try:
            version = subprocess.run(
                ["git", "describe", "--tags", "--always", "--dirty"],
                cwd=self.config["_project_root"], capture_output=True, text=True, check=True,
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            version = "unknown"
        config = {k: v for k, v in self.config.items() if not k.startswith("_")}
        info = {"code_version": version, "stage_seconds": self.stage_seconds,
                "filtered_camera_tracks": getattr(self, "filtered_camera_tracks", 0),
                "config": config}
        (self.output_dir / "run_info.json").write_text(
            json.dumps(info, indent=2, default=str), encoding="utf-8"
        )

    def _inference_cache_path(self) -> Path | None:
        """Cache file for the model stage, keyed by everything that changes its output.

        Detection, tracking and Re-ID dominate run time but do not depend on the
        split/stitch/matching thresholds. With ``cache.enabled`` those thresholds can
        be re-tuned in seconds instead of re-running both models.
        """
        cfg = self.config.get("cache", {})
        if not cfg.get("enabled", False):
            return None
        import hashlib
        import json

        videos = [
            (camera["id"], str(camera["resolved_path"]), camera["time_offset_seconds"],
             camera["resolved_path"].stat().st_size if camera["resolved_path"].exists() else 0)
            for camera in self.camera_configs
        ]
        tracker_file = project_path(self.config, self.config["tracker"]["config_path"])
        key = json.dumps({
            "detector": self.config["detector"], "reid": self.config["reid"],
            "tracker": tracker_file.read_text(encoding="utf-8"),
            "tracker_options": {k: v for k, v in self.config["tracker"].items()
                                if k != "config_path"},
            "videos": videos,
            "format": 1,
        }, sort_keys=True, default=str)
        digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]
        directory = project_path(self.config, cfg.get("directory", "demo/outputs/cache"))
        return directory / f"inference_{digest}.pkl"

    def _load_inference_cache(self) -> bool:
        path = self._inference_cache_path()
        if path is None or not path.is_file():
            return False
        import pickle

        with path.open("rb") as stream:
            state = pickle.load(stream)
        self.database, self.observations, self.frame_diagnostics = state
        print(f"[cache] Loaded detection/tracking/Re-ID results from {path.name}")
        return True

    def _save_inference_cache(self) -> None:
        path = self._inference_cache_path()
        if path is None:
            return
        import pickle

        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as stream:
            pickle.dump((self.database, self.observations, self.frame_diagnostics), stream,
                        protocol=pickle.HIGHEST_PROTOCOL)

    def run(self) -> PipelineSummary:
        total_steps = len(self.camera_configs) + 5
        clock = time.perf_counter()
        if not self._load_inference_cache():
            for index, camera in enumerate(self.camera_configs, start=2):
                print(f"[{index}/{total_steps}] Processing camera {camera['id']}")
                self._process_camera(camera)
            self._save_inference_cache()
        self.stage_seconds["detect_track_reid"] = time.perf_counter() - clock
        clock = time.perf_counter()
        self.database.finalize()
        tracks = self.database.values()
        self._save_local_tracks(tracks)

        split_step = len(self.camera_configs) + 2
        print(f"[{split_step}/{total_steps}] Splitting appearance-inconsistent local tracks")
        split_cfg = self.config.get("tracklet_split", {})
        segmentation = TrackSegmenter(
            int(split_cfg.get("window_size", 4)),
            float(split_cfg.get("change_similarity_threshold", 0.65)),
            int(split_cfg.get("min_separation_frames", 20)),
            int(split_cfg.get("min_segment_embeddings", 4)),
            float(split_cfg.get("outlier_similarity_threshold", 0.55)),
            bool(split_cfg.get("enabled", True)),
        ).split(tracks)

        stitching_step = len(self.camera_configs) + 3
        print(f"[{stitching_step}/{total_steps}] Stitching same-camera track segments")
        intra_cfg = self.config.get("intra_camera", {})
        stitching = IntraCameraMatcher(
            float(intra_cfg.get("similarity_threshold", 0.78)),
            float(intra_cfg.get("max_time_gap_seconds", 120.0)),
            float(intra_cfg.get("time_penalty_weight", 0.05)),
            int(intra_cfg.get("min_embeddings", 2)),
            bool(intra_cfg.get("enabled", True)),
            float(intra_cfg.get("duplicate_similarity_threshold", 0.82)),
            float(intra_cfg.get("duplicate_iou_threshold", 0.60)),
            float(intra_cfg.get("duplicate_frame_ratio_threshold", 0.70)),
            float(intra_cfg.get("duplicate_center_distance_ratio", 0.25)),
            int(intra_cfg.get("duplicate_max_overlap_frames", 45)),
            float(intra_cfg.get("duplicate_max_overlap_ratio", 0.30)),
            int(intra_cfg.get("duplicate_min_shared_frames", 2)),
            bool(intra_cfg.get("motion_link_enabled", False)),
            int(intra_cfg.get("motion_max_gap_frames", 30)),
            float(intra_cfg.get("motion_max_center_ratio", 0.75)),
            float(intra_cfg.get("motion_min_similarity", 0.50)),
        ).assign(segmentation.segments)
        self._save_track_segments(segmentation, stitching)
        self._save_camera_tracks(stitching)
        self._save_intra_camera_matches(stitching)
        self._save_diagnostics(segmentation, stitching)

        matching_step = len(self.camera_configs) + 4
        print(f"[{matching_step}/{total_steps}] Performing cross-camera matching")
        matching_cfg = self.config["matching"]
        similarity_dataframe(
            segmentation.segments, include_same_camera=True
        ).to_csv(self.output_dir / "local_similarity_matrix.csv")
        similarity_dataframe(stitching.camera_tracks, id_prefix="C").to_csv(
            self.output_dir / "similarity_matrix.csv"
        )
        candidates = self._filter_camera_tracks(stitching.camera_tracks)
        network = self._camera_network()
        pair_prior = None
        if network is not None:
            # Association sees every camera on the building's common clock; keys
            # are unchanged, so the result maps straight back to the CIDs.
            candidates = [network.retime(track) for track in candidates]
            if self.config["camera_network"].get("use_prior", True):
                pair_prior = network
        assignment = self._associate(candidates, matching_cfg, pair_prior)
        if network is not None:
            self._save_network(network)
        assignment = self._with_unassigned(assignment, stitching.camera_tracks)
        self._save_global_tracks(segmentation.segments, stitching, assignment)
        camera_ids, global_ids = self._identity_maps(
            segmentation, stitching, assignment
        )

        self._save_frame_tracks(global_ids, camera_ids)
        self.stage_seconds["repair_and_matching"] = time.perf_counter() - clock

        print(f"[{total_steps}/{total_steps}] Rendering output videos")
        clock = time.perf_counter()
        # Rendering is decode/draw/encode on the CPU; OpenCV releases the GIL, so threads scale.
        workers = max(1, int(self.config["output"].get("render_workers", 3)))
        with ThreadPoolExecutor(max_workers=min(workers, len(self.camera_configs))) as pool:
            futures = [
                pool.submit(self._render_camera, camera, global_ids, camera_ids)
                for camera in self.camera_configs
            ]
            for future in futures:
                future.result()
        self.stage_seconds["render"] = time.perf_counter() - clock
        self._save_run_info()

        counts = {
            camera["id"]: len(self.database.for_camera(camera["id"]))
            for camera in self.camera_configs
        }
        camera_counts = {
            camera["id"]: sum(
                track.camera_id == camera["id"] for track in stitching.camera_tracks
            )
            for camera in self.camera_configs
        }
        return PipelineSummary(
            counts, camera_counts, len(stitching.accepted_matches),
            len(assignment.global_tracks), len(assignment.accepted_matches),
            self.output_dir, dict(self.stage_seconds),
        )
