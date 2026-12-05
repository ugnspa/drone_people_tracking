from config import INPUT, OUTPUT, RUN
from pipeline import process_video


if __name__ == "__main__":
    result = process_video(INPUT, OUTPUT, RUN)
    print(f"{OUTPUT} | track IDs: {result['track_id_count']} | "
          f"estimated people: {result['estimated_identity_count']} | "
          f"{result['processing_fps']:.1f} FPS")
