from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from tqdm import tqdm

import config
import utils
from model import BirdDetector
from tracker import BirdTracker


def pipeline(video_path: str) -> Dict[str, Any]:

    root = Path(__file__).resolve().parent
    data_dir = root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    base_name = Path(video_path).stem
    output_video_path = str(data_dir / f"{base_name}_OUTPUT.mp4")
    output_json_path = str(data_dir / f"{base_name}_STATS.json")

    roi_path = data_dir / "roi_polygon.npy"
    if roi_path.exists():
        roi_polygon = np.load(str(roi_path))
    else:
        roi_polygon = getattr(config, "ROI_POLYGON", None)
        if roi_polygon is None:
            raise FileNotFoundError(
                f"ROI file not found at {roi_path}. Create it (roi_polygon.npy), "
                "or define ROI_POLYGON in config.py."
            )
        roi_polygon = np.array(roi_polygon, dtype=np.int32)
        np.save(str(roi_path), roi_polygon)

    validation_enabled = getattr(config, "VALIDATION_ENABLED", True)
    bird_tracker = BirdTracker(roi_polygon, validation_enabled=validation_enabled, config=config)

    yolo_path = getattr(config, "YOLO_MODEL_PATH", "data/yolo11x.pt")
    sam_path = getattr(config, "SAM_MODEL_PATH", "sam2_b.pt")
    detector = BirdDetector(yolo_model_path=yolo_path, sam_model_path=sam_path)

    # Video setup
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    out_fps = getattr(config, "OUTPUT_VIDEO_FPS", None) or fps
    codec = getattr(config, "OUTPUT_VIDEO_CODEC", "mp4v")
    fourcc = cv2.VideoWriter_fourcc(*codec)
    out = cv2.VideoWriter(output_video_path, fourcc, out_fps, (width, height))

    print(f"Video info: {frame_count} total frames at {fps:.1f} fps")
    print(f"Post-entry validation: {'ENABLED' if bird_tracker.validation_enabled else 'DISABLED'}")

    all_results: List[Dict[str, Any]] = []
    frame_idx = 0

    yolo_conf = getattr(config, "YOLO_CONFIDENCE", 0.08)
    bird_min_conf = getattr(config, "YOLO_MIN_BIRD_CONFIDENCE", 0.05)
    yolo_iou = getattr(config, "YOLO_IOU", 0.4)
    yolo_max_det = getattr(config, "YOLO_MAX_DET", 100)

    text_font = getattr(config, "TEXT_FONT", cv2.FONT_HERSHEY_SIMPLEX)
    text_scale_large = getattr(config, "TEXT_SCALE_LARGE", 1.0)
    text_scale_medium = getattr(config, "TEXT_SCALE_MEDIUM", 0.6)
    text_scale_small = getattr(config, "TEXT_SCALE_SMALL", 0.4)
    text_thick_large = getattr(config, "TEXT_THICKNESS_LARGE", 2)
    text_thick_medium = getattr(config, "TEXT_THICKNESS_MEDIUM", 1)

    with tqdm(total=frame_count, desc="Processing multiple birds") as pbar:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            try:
                vis_frame = frame.copy()

                # Draw ROI
                cv2.polylines(
                    vis_frame, [roi_polygon.astype(np.int32)], isClosed=True, color=(0, 255, 255), thickness=2
                )
                cv2.putText(
                    vis_frame,
                    "CHIMNEY ROI",
                    (int(roi_polygon[0][0]), int(roi_polygon[0][1]) - 10),
                    text_font,
                    0.6,
                    (0, 255, 255),
                    2,
                )

                # Detection
                yolo_results = detector.detect_birds_yolo(
                    frame, confidence=yolo_conf, iou=yolo_iou, max_det=yolo_max_det
                )

                # Filter for birds + confidences
                bird_boxes, bird_confidences = detector.filter_bird_detections(
                    yolo_results, min_confidence=bird_min_conf
                )

                bird_detections: List[Dict[str, Any]] = []

                if bird_boxes:
                    sam_result = detector.segment_birds_sam(frame, bird_boxes)
                    if sam_result is not None and getattr(sam_result, "masks", None) is not None:
                        masks = sam_result.masks.data.cpu().numpy()

                        for i, mask in enumerate(masks):
                            try:
                                conf = float(bird_confidences[i])
                                sam2_mask_id = bird_tracker.get_sam2_mask_id(mask, mask_index=i)

                                bird_detections.append(
                                    {
                                        "mask": mask,
                                        "confidence": conf,
                                        "bbox": bird_boxes[i],
                                        "frame_idx": frame_idx,
                                        "sam2_mask_id": sam2_mask_id,
                                    }
                                )

                                # Visualization contours
                                color = [int(c) for c in np.random.randint(80, 220, 3)]
                                mask_img = (mask * 255).astype(np.uint8)
                                contours, _ = cv2.findContours(mask_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                                if contours:
                                    cv2.drawContours(vis_frame, contours, -1, color, 2)
                                    centroid = bird_tracker.get_mask_centroid(mask)
                                    if centroid and 0 <= centroid[0] < width and 0 <= centroid[1] < height:
                                        cv2.putText(
                                            vis_frame,
                                            f"{conf:.2f}",
                                            (centroid[0] + 5, centroid[1] - 5),
                                            text_font,
                                            0.4,
                                            color,
                                            1,
                                        )
                            except Exception:
                                continue

                # Update tracking
                bird_tracker.update_tracks(bird_detections)

                tracking_info = bird_tracker.get_tracking_info()
                current_count = tracking_info["total_birds_entered"]

                # Text overlay
                overlay = vis_frame.copy()
                cv2.rectangle(overlay, (5, 5), (450, 150), (0, 0, 0), -1)
                vis_frame = cv2.addWeighted(vis_frame, 0.8, overlay, 0.2, 0)

                cv2.putText(
                    vis_frame,
                    f"BIRDS COUNTED: {current_count}",
                    (10, 35),
                    text_font,
                    text_scale_large,
                    (0, 255, 0),
                    text_thick_large,
                )

                cv2.putText(
                    vis_frame,
                    f"Frame: {frame_idx:03d}/{frame_count} | Detected: {len(bird_detections):02d}",
                    (10, 65),
                    text_font,
                    text_scale_medium,
                    (255, 255, 255),
                    text_thick_medium,
                )

                cv2.putText(
                    vis_frame,
                    f"Active: {tracking_info['active_tracks']:02d} | Lost: {tracking_info['recently_lost_tracks']:02d}",
                    (10, 90),
                    text_font,
                    text_scale_medium,
                    (255, 255, 255),
                    text_thick_medium,
                )

                if bird_tracker.validation_enabled:
                    pending_count = tracking_info.get("pending_validation", 0)
                    cv2.putText(
                        vis_frame,
                        f"Pending validation: {pending_count:02d}",
                        (10, 115),
                        text_font,
                        text_scale_medium,
                        (255, 255, 0),
                        text_thick_medium,
                    )
                else:
                    cv2.putText(
                        vis_frame,
                        "Validation: DISABLED",
                        (10, 115),
                        text_font,
                        text_scale_medium,
                        (128, 128, 128),
                        text_thick_medium,
                    )

                # Show counted birds as dots
                for track_id, track_data in bird_tracker.bird_tracks.items():
                    if track_data.get("entered_roi", False) and "entry_location" in track_data:
                        entry_point = track_data["entry_location"]
                        if (
                            entry_point
                            and len(entry_point) == 2
                            and 0 <= entry_point[0] < width
                            and 0 <= entry_point[1] < height
                        ):
                            if bird_tracker.validation_enabled:
                                if track_id in bird_tracker.birds_entered_roi:
                                    color = (0, 255, 0)
                                    label = f"#{track_id}"
                                elif track_id in bird_tracker.pending_validation_birds:
                                    color = (0, 255, 255)
                                    label = f"#{track_id}?"
                                else:
                                    continue
                            else:
                                if track_id in bird_tracker.birds_entered_roi:
                                    color = (0, 255, 0)
                                    label = f"#{track_id}"
                                else:
                                    continue

                            cv2.circle(vis_frame, tuple(entry_point), 3, color, -1)
                            cv2.putText(
                                vis_frame,
                                label,
                                (entry_point[0] + 6, entry_point[1] - 3),
                                text_font,
                                0.3,
                                color,
                                1,
                            )

                # Save frame data
                all_results.append(
                    {
                        "frame_idx": frame_idx,
                        "total_count": current_count,
                        "birds_detected": len(bird_detections),
                        "active_tracks": tracking_info["active_tracks"],
                    }
                )

                out.write(vis_frame)
                frame_idx += 1
                pbar.update(1)

            except Exception as e:
                print(f"Error at frame {frame_idx}: {e}")
                frame_idx += 1
                pbar.update(1)
                continue

    cap.release()
    out.release()

    # End processing
    final_birds_added = bird_tracker.process_end_of_video()
    final_count = bird_tracker.get_count()
    final_tracking_info = bird_tracker.get_tracking_info()

    final_results: Dict[str, Any] = {
        "summary": {
            "video_file": os.path.basename(video_path),
            "total_frames_processed": frame_idx,
            "total_birds_counted": final_count,
            "birds_added_at_end": final_birds_added,
            "method": "multiple_bird_tracking_with_optional_validation",
            "validation_enabled": bird_tracker.validation_enabled,
        },
        "frame_by_frame": all_results,
        "roi_polygon": roi_polygon.tolist(),
    }

    if bird_tracker.validation_enabled:
        final_results["summary"]["validation_stats"] = final_tracking_info.get("validation_stats", {})

    # Save results JSON
    try:
        with open(output_json_path, "w", encoding="utf-8") as f:
            json.dump(final_results, f, indent=getattr(config, "OUTPUT_JSON_INDENT", 4))
        print(f"Results JSON saved: {output_json_path}")
    except Exception as e:
        print(f"Warning: Could not save JSON results: {e}")

    print("\nPROCESSING COMPLETE!")
    print(f"FINAL COUNT: {final_count} birds")
    print(f"End-of-video adds: +{final_birds_added} birds")
    print(f"Output video: {output_video_path}")

    if bird_tracker.validation_enabled:
        validation_stats = final_tracking_info.get("validation_stats", {})
        print(f"Validated as real: {validation_stats.get('validated_real', 0)} birds")
        print(f"Rejected as false: {validation_stats.get('rejected_false', 0)} birds")
    else:
        print("Validation disabled: birds counted immediately.")

    return final_results


def export_segment_opencv(start: str, end: str,
                          in_path: str = "data/downloaded_video.mp4") -> str:
    cap = cv2.VideoCapture(in_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {in_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if w <= 0 or h <= 0:
        raise RuntimeError(f"Invalid frame size: {w}x{h}")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    start_s = utils.time_str_to_seconds(start)
    end_s = utils.time_str_to_seconds(end)
    if end_s <= start_s:
        raise ValueError("Segment end must be > start")

    out_path = f"data/downloaded_video_{start.replace(':','-')}_to_{end.replace(':','-')}.mp4"

    writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open VideoWriter for: {out_path}")

    # Try frame seeking first
    start_f = int(round(start_s * fps))
    end_f = int(round(end_s * fps))

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
    pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES))

    # If frame seeking didn't land close, fall back to time seeking
    if abs(pos - start_f) > int(fps):  # > ~1s off
        cap.set(cv2.CAP_PROP_POS_MSEC, start_s * 1000.0)

    written = 0
    while True:
        cur_f = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        if cur_f >= end_f:
            break

        ok, frame = cap.read()
        if not ok:
            break

        writer.write(frame)
        written += 1

    writer.release()
    cap.release()

    if written == 0 or not os.path.exists(out_path) or os.path.getsize(out_path) < 1000:
        raise RuntimeError(
            f"Segment export produced no data (written={written}). "
            f"Check timestamps, fps={fps}, and whether the source video is readable."
        )

    print(
        f"Wrote {out_path} | frames ~[{start_f}, {end_f}) "
        f"| seconds [{start_s}, {end_s}) | written_frames={written}"
    )
    return out_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=str, default=None, help="Start timestamp MM:SS")
    parser.add_argument("--end", type=str, default=None, help="End timestamp MM:SS")
    args = parser.parse_args()

    out_path = export_segment_opencv(args.start, args.end)
    pipeline(out_path)


if __name__ == "__main__":
    main()
