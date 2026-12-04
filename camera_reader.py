"""Camera stream parquet reader convenience module."""
from drivesearch.camera_reader import CameraFrame, CameraReader, main

__all__ = ["CameraReader", "CameraFrame", "main"]

if __name__ == "__main__":
    import sys
    sys.exit(main())
