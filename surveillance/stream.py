import cv2
import time
import threading
import queue
import logging
from typing import Optional, Tuple, Union

logger = logging.getLogger(__name__)


class ThreadedCameraStream:
    """
    High-performance multi-threaded video stream reader.
    
    Supports:
      - RTSP / RTMP / HTTP streams (with auto-reconnect and zero-latency frame dropping)
      - USB Webcams (numeric index 0, 1, ...)
      - Local video files (.mp4, .avi, etc.)

    In live streaming mode (RTSP/Webcam), OpenCV's internal decoding buffer can build up 
    several seconds of lag if inference takes longer than frame intervals.
    ThreadedCameraStream continuously empties the hardware buffer in a background thread 
    and guarantees the inference engine always gets the most recent real-time frame.
    """

    def __init__(
        self,
        source: Union[str, int],
        is_live: Optional[bool] = None,
        reconnect_interval_sec: float = 3.0,
        max_reconnect_attempts: int = 10,
        target_fps: Optional[float] = None,
        keep_alive_on_eof: bool = False,
    ):
        """
        Args:
            source: Video path, RTSP/HTTP URL, or camera index (int or str digit).
            is_live: If True, operates in zero-lag live mode (drops stale frames).
                     If None, automatically detected (True for RTSP/webcam, False for files).
            reconnect_interval_sec: Wait time between reconnect attempts on dropped RTSP streams.
            max_reconnect_attempts: Number of reconnection retries before failing.
            target_fps: Desired capture rate cap (optional).
        """
        # Parse source (convert numeric strings like "0" to int)
        if isinstance(source, str) and source.isdigit():
            self.source = int(source)
        else:
            self.source = source

        # Auto-detect live mode if not explicitly provided
        if is_live is None:
            if isinstance(self.source, int):
                self.is_live = True
            elif isinstance(self.source, str) and (
                self.source.startswith("rtsp://")
                or self.source.startswith("rtmp://")
                or self.source.startswith("http://")
                or self.source.startswith("https://")
            ):
                self.is_live = True
            else:
                self.is_live = False
        else:
            self.is_live = is_live

        self.reconnect_interval_sec = reconnect_interval_sec
        self.max_reconnect_attempts = max_reconnect_attempts
        self.target_fps = target_fps
        self.keep_alive_on_eof = keep_alive_on_eof

        self.cap: Optional[cv2.VideoCapture] = None
        self.running = False
        self.thread: Optional[threading.Thread] = None

        # Thread synchronization
        self.lock = threading.Lock()
        self.latest_frame = None
        self.has_new_frame = False
        self.is_connected = False
        self.stopped = False

        # Queue for file mode to avoid dropping frames unless in live mode
        self.frame_queue = queue.Queue(maxsize=30) if not self.is_live else None

        # Playback & seek state (for file mode)
        self.total_frames = 0
        self.duration_sec = 0.0
        self.current_frame_idx = 0
        self._reader_eof = False
        self._seek_requested: Optional[int] = None
        self._seek_epoch = 0

        # Statistics
        self.width = 0
        self.height = 0
        self.source_fps = 30.0
        self.total_frames_read = 0
        self.dropped_frames = 0
        self.last_frame_timestamp = 0.0

        self._initialize_capture()

    def _initialize_capture(self) -> bool:
        """Initialize or re-initialize the OpenCV VideoCapture object."""
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass

        logger.info(f"Connecting to video source: {self.source}")
        
        # Configure backend hints for RTSP streams or USB webcams
        if isinstance(self.source, str) and self.source.startswith("rtsp://"):
            # Set transport to TCP to prevent UDP packet drop artifacts
            # and minimize OpenCV buffer size
            self.cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        elif isinstance(self.source, int):
            # USB Webcam on Windows: CAP_DSHOW provides fast startup and stable DirectShow access
            self.cap = cv2.VideoCapture(self.source, cv2.CAP_DSHOW) if hasattr(cv2, "CAP_DSHOW") else cv2.VideoCapture(self.source)
            if not self.cap or not self.cap.isOpened():
                self.cap = cv2.VideoCapture(self.source)
        else:
            self.cap = cv2.VideoCapture(self.source)

        if not self.cap or not self.cap.isOpened():
            logger.warning(f"Failed to open video source: {self.source}")
            self.is_connected = False
            return False

        # Read camera/video metadata
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.source_fps = fps if (fps and fps > 0 and fps < 120) else 30.0

        if not self.is_live:
            total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.total_frames = total if total > 0 else 0
            self.duration_sec = (
                (self.total_frames / self.source_fps)
                if (self.total_frames > 0 and self.source_fps > 0)
                else 0.0
            )
        else:
            self.total_frames = 0
            self.duration_sec = 0.0

        if self.is_live:
            # Set buffer size to 1 to reduce lag on supported backends
            try:
                self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass

        self.is_connected = True
        logger.info(
            f"Successfully connected to source: {self.source} "
            f"({self.width}x{self.height} @ {self.source_fps:.1f} FPS, Live={self.is_live})"
        )
        return True

    def start(self) -> "ThreadedCameraStream":
        """Start the background frame capture thread."""
        if self.running:
            return self

        self.running = True
        self.stopped = False
        self.thread = threading.Thread(target=self._capture_worker, daemon=True)
        self.thread.start()
        return self

    @property
    def at_eof(self) -> bool:
        """True only when capture reached EOF AND all buffered frames were consumed."""
        with self.lock:
            q_empty = self.frame_queue is None or self.frame_queue.empty()
            return self._reader_eof and q_empty

    def _drain_frame_queue(self):
        """Empty buffered frames in file mode (caller holds self.lock or is capture worker)."""
        if self.frame_queue is None:
            return
        while True:
            try:
                self.frame_queue.get_nowait()
            except queue.Empty:
                break

    def seek_frame(self, frame_idx: int) -> bool:
        """Seek to a specific 0-based frame index (file streams only)."""
        if self.is_live or self.cap is None:
            return False
        target = max(0, int(frame_idx))
        if self.total_frames > 0:
            target = min(target, self.total_frames - 1)
        with self.lock:
            self._seek_requested = target
            self._seek_epoch += 1
            self._reader_eof = False
            self.current_frame_idx = target
            self._drain_frame_queue()
        return True

    def seek_time(self, seconds: float) -> bool:
        """Seek to a specific timestamp in seconds (file streams only)."""
        if self.is_live:
            return False
        fps = self.source_fps if self.source_fps > 0 else 30.0
        return self.seek_frame(int(round(max(0.0, seconds) * fps)))

    def get_playback_info(self) -> dict:
        """Return thread-safe playback metadata for the active stream."""
        with self.lock:
            curr = self.current_frame_idx
            total = self.total_frames
            fps = self.source_fps
            q_empty = self.frame_queue is None or self.frame_queue.empty()
            at_eof = self._reader_eof and q_empty
        curr_sec = (curr / fps) if (not self.is_live and fps > 0) else 0.0
        return {
            "is_live": self.is_live,
            "current_frame": curr,
            "total_frames": total,
            "fps": round(fps, 2),
            "current_sec": round(curr_sec, 2),
            "duration_sec": round(self.duration_sec, 2),
            "at_eof": at_eof,
        }

    def _capture_worker(self):
        """Worker thread loop continuously reading frames from the capture device."""
        reconnect_attempts = 0
        consecutive_read_failures = 0
        min_frame_time = (1.0 / self.target_fps) if self.target_fps else 0.0
        with self.lock:
            capture_epoch = self._seek_epoch
        next_frame_idx = 0

        while self.running:
            loop_start = time.time()

            if not self.is_live:
                seek_target = None
                with self.lock:
                    if self._seek_requested is not None:
                        seek_target = self._seek_requested
                        self._seek_requested = None
                        capture_epoch = self._seek_epoch
                        self._drain_frame_queue()
                        self._reader_eof = False
                    eof_now = self._reader_eof

                if seek_target is not None and self.cap is not None and self.cap.isOpened():
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, seek_target)
                    next_frame_idx = seek_target
                elif eof_now and self.keep_alive_on_eof:
                    time.sleep(0.05)
                    continue

            if not self.is_connected or self.cap is None or not self.cap.isOpened():
                if not self.is_live:
                    # For offline video files, once disconnected/ended, we stop
                    break

                if reconnect_attempts >= self.max_reconnect_attempts:
                    logger.error("Maximum reconnection attempts reached. Halting capture worker.")
                    break

                reconnect_attempts += 1
                logger.warning(
                    f"Attempting to reconnect ({reconnect_attempts}/{self.max_reconnect_attempts}) in {self.reconnect_interval_sec}s..."
                )
                time.sleep(self.reconnect_interval_sec)
                if self._initialize_capture():
                    reconnect_attempts = 0
                    consecutive_read_failures = 0
                continue

            # Read frame
            ret, frame = self.cap.read()

            if not ret or frame is None:
                if self.is_live:
                    consecutive_read_failures += 1
                    # Webcams or network streams may drop transient frames during sensor warmup or network jitter
                    if consecutive_read_failures < 15:
                        time.sleep(0.04)
                        continue
                    logger.warning("Multiple consecutive frame read failures on live stream. Triggering reconnect...")
                    self.is_connected = False
                    consecutive_read_failures = 0
                    continue
                else:
                    # End of file reached
                    if self.keep_alive_on_eof:
                        with self.lock:
                            self._reader_eof = True
                        time.sleep(0.05)
                        continue
                    logger.info("End of video stream reached.")
                    break

            consecutive_read_failures = 0
            self.total_frames_read += 1
            now = time.time()

            if self.is_live:
                # Live mode: overwrite latest frame immediately
                with self.lock:
                    if self.has_new_frame:
                        self.dropped_frames += 1
                    self.latest_frame = frame
                    self.has_new_frame = True
                    self.last_frame_timestamp = now
            else:
                pos_after = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))
                frame_pos = (pos_after - 1) if pos_after > 0 else next_frame_idx
                next_frame_idx = frame_pos + 1
                # File mode: queue frames so none are lost, aborting put immediately if a seek arrives
                while self.running:
                    with self.lock:
                        if self._seek_requested is not None or self._seek_epoch != capture_epoch:
                            break
                    try:
                        self.frame_queue.put((frame, now, frame_pos, capture_epoch), timeout=0.1)
                        break
                    except queue.Full:
                        continue

            # Optional FPS throttling
            if min_frame_time > 0:
                elapsed = time.time() - loop_start
                if elapsed < min_frame_time:
                    time.sleep(min_frame_time - elapsed)

        self.is_connected = False
        self.stopped = True
        logger.info("Capture worker exited.")

    def read(self) -> Tuple[bool, Optional[cv2.typing.MatLike], float]:
        """
        Retrieve the latest frame.
        
        Returns:
            (success, frame, timestamp)
        """
        if self.is_live:
            with self.lock:
                if self.latest_frame is not None:
                    frame = self.latest_frame.copy()
                    ts = self.last_frame_timestamp
                    self.has_new_frame = False
                    return True, frame, ts
                return False, None, 0.0
        else:
            # File mode
            deadline = time.time() + 0.5
            while True:
                remaining = deadline - time.time()
                if remaining <= 0:
                    return False, None, 0.0
                try:
                    frame, ts, frame_pos, item_epoch = self.frame_queue.get(
                        timeout=min(0.1, remaining)
                    )
                    with self.lock:
                        if item_epoch != self._seek_epoch:
                            continue
                        self.current_frame_idx = frame_pos
                    return True, frame, ts
                except queue.Empty:
                    if self.stopped or self.at_eof:
                        return False, None, 0.0
                    continue

    def stop(self):
        """Stop capture thread and release hardware resources."""
        self.running = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=2.0)
        if self.cap:
            try:
                self.cap.release()
            except Exception:
                pass
        self.is_connected = False
        self.stopped = True
        logger.info("ThreadedCameraStream stopped.")

    def __enter__(self):
        return self.start()

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()
