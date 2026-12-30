
import streamlit as st
import cv2
import tempfile
import os
import pandas as pd
from ultralytics import YOLO

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Smart Crowd Monitoring",
    page_icon="👥",
    layout="wide"
)

st.title("👥 Smart Crowd Monitoring System")

st.markdown(
    "### AI-Based Human Detection and Crowd Analytics"
)

st.divider()

# ==========================================
# 2. SESSION STATE
# ==========================================

defaults = {
    "status": "stopped",
    "cap": None,
    "video_path": None,
    "video_name": None,
    "entry": 0,
    "exit": 0,
    "counted_ids": set(),
    "previous_positions": {},
    "frame_number": 0,
    "report": [],
    "line_y": None,
    "max_people": 0
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

# ==========================================
# 3. SIDEBAR SETTINGS
# ==========================================

st.sidebar.title("⚙️ Monitoring Settings")

confidence = st.sidebar.slider(
    "Detection Confidence",
    0.1,
    1.0,
    0.30,
    0.05
)

image_size = st.sidebar.selectbox(
    "Detection Resolution",
    [640, 960, 1280],
    index=2
)

st.sidebar.subheader("Crowd Density Thresholds")

low_limit = st.sidebar.number_input(
    "Low density maximum",
    min_value=1,
    value=5
)

medium_limit = st.sidebar.number_input(
    "Medium density maximum",
    min_value=2,
    value=15
)

if medium_limit <= low_limit:
    st.sidebar.error(
        "Medium limit must be greater than low limit."
    )
    st.stop()

uploaded_video = st.sidebar.file_uploader(
    "Upload CCTV Video",
    type=["mp4", "avi", "mov"]
)

# ==========================================
# 4. LOAD YOLO MODEL
# ==========================================

@st.cache_resource
def load_model():
    return YOLO("yolov8s.pt")


with st.spinner("Loading YOLOv8s model..."):
    model = load_model()

# ==========================================
# 5. HELPER FUNCTIONS
# ==========================================

def get_density(count):

    if count <= low_limit:
        return "LOW"

    elif count <= medium_limit:
        return "MEDIUM"

    return "HIGH"


def stop_video():

    cap = st.session_state.cap

    if cap is not None:
        cap.release()

    st.session_state.cap = None
    st.session_state.status = "stopped"


def reset_monitoring():

    st.session_state.entry = 0
    st.session_state.exit = 0
    st.session_state.counted_ids = set()
    st.session_state.previous_positions = {}
    st.session_state.frame_number = 0
    st.session_state.report = []
    st.session_state.line_y = None
    st.session_state.max_people = 0


# ==========================================
# 6. HANDLE VIDEO UPLOAD
# ==========================================

if uploaded_video is not None:

    if st.session_state.video_name != uploaded_video.name:

        stop_video()

        if st.session_state.video_path:
            if os.path.exists(st.session_state.video_path):
                os.unlink(st.session_state.video_path)

        suffix = os.path.splitext(
            uploaded_video.name
        )[1] or ".mp4"

        temp_file = tempfile.NamedTemporaryFile(
            delete=False,
            suffix=suffix
        )

        temp_file.write(uploaded_video.getvalue())
        temp_file.close()

        st.session_state.video_path = temp_file.name
        st.session_state.video_name = uploaded_video.name

        reset_monitoring()

else:

    if st.session_state.video_path:
        stop_video()

        if os.path.exists(st.session_state.video_path):
            os.unlink(st.session_state.video_path)

    st.session_state.video_path = None
    st.session_state.video_name = None


# ==========================================
# 7. DASHBOARD
# ==========================================

if st.session_state.video_path is None:

    st.info(
        "Upload a CCTV video from the sidebar to begin monitoring."
    )

else:

    st.success(
        f"Video ready: {st.session_state.video_name}"
    )

    st.subheader("🎥 Live Crowd Monitoring")

    # ======================================
    # VIDEO CONTROL BUTTONS
    # ======================================

    c1, c2, c3, c4 = st.columns(4)

    with c1:

        if st.button(
            "▶ Start",
            use_container_width=True
        ):

            if st.session_state.status == "stopped":

                reset_monitoring()

                cap = cv2.VideoCapture(
                    st.session_state.video_path
                )

                if cap.isOpened():

                    st.session_state.cap = cap
                    st.session_state.status = "running"

                else:

                    cap.release()
                    st.error("Unable to open CCTV video.")

    with c2:

        if st.button(
            "⏸ Pause",
            use_container_width=True
        ):

            if st.session_state.status == "running":
                st.session_state.status = "paused"

    with c3:

        if st.button(
            "▶ Resume",
            use_container_width=True
        ):

            if st.session_state.status == "paused":
                st.session_state.status = "running"

    with c4:

        if st.button(
            "⏹ Stop",
            use_container_width=True
        ):

            stop_video()

    # ======================================
    # MONITORING STATUS
    # ======================================

    if st.session_state.status == "running":

        st.success("Monitoring is running")

    elif st.session_state.status == "paused":

        st.warning("Monitoring is paused")

    else:

        st.info("Monitoring is stopped")

    st.divider()

    # ======================================
    # 8. LIVE MONITORING FRAGMENT
    # ======================================

    @st.fragment(run_every=0.1)
    def monitoring_panel():

        if st.session_state.status == "running":

            cap = st.session_state.cap

            if cap is None or not cap.isOpened():

                stop_video()
                st.error("Video is unavailable.")
                return

            ret, frame = cap.read()

            if not ret:

                stop_video()
                st.success("Video processing completed!")
                return

            st.session_state.frame_number += 1

            height, width = frame.shape[:2]

            if st.session_state.line_y is None:

                st.session_state.line_y = height // 2

            line_y = st.session_state.line_y

            # Draw counting line

            cv2.line(
                frame,
                (0, line_y),
                (width, line_y),
                (255, 0, 0),
                3
            )

            # ==================================
            # YOLO + BYTETRACK
            # ==================================

            results = model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                classes=[0],
                conf=confidence,
                iou=0.50,
                imgsz=image_size,
                verbose=False
            )

            current_count = 0

            for result in results:

                if result.boxes is None:
                    continue

                for box in result.boxes:

                    if box.id is None:
                        continue

                    track_id = int(box.id[0])

                    x1, y1, x2, y2 = map(
                        int,
                        box.xyxy[0].tolist()
                    )

                    center_x = (x1 + x2) // 2
                    center_y = (y1 + y2) // 2

                    current_count += 1

                    # ==================================
                    # ENTRY AND EXIT COUNTING
                    # ==================================

                    previous_positions = (
                        st.session_state.previous_positions
                    )

                    counted_ids = st.session_state.counted_ids

                    if track_id in previous_positions:

                        previous_y = previous_positions[track_id]

                        if track_id not in counted_ids:

                            if previous_y < line_y <= center_y:

                                st.session_state.entry += 1
                                counted_ids.add(track_id)

                            elif previous_y > line_y >= center_y:

                                st.session_state.exit += 1
                                counted_ids.add(track_id)

                    previous_positions[track_id] = center_y

                    # Draw bounding box

                    cv2.rectangle(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        (0, 255, 0),
                        2
                    )

                    # Tracking ID

                    cv2.putText(
                        frame,
                        f"ID: {track_id}",
                        (x1, max(y1 - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2
                    )

                    # Centre point

                    cv2.circle(
                        frame,
                        (center_x, center_y),
                        4,
                        (0, 0, 255),
                        -1
                    )

            # ==================================
            # CROWD DENSITY
            # ==================================

            density = get_density(current_count)

            if density == "LOW":

                density_color = (0, 255, 0)

            elif density == "MEDIUM":

                density_color = (0, 255, 255)

            else:

                density_color = (0, 0, 255)

            cv2.putText(
                frame,
                f"Crowd Density: {density}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                density_color,
                2
            )

            # Update maximum people

            st.session_state.max_people = max(
                st.session_state.max_people,
                current_count
            )

            # ==================================
            # SAVE MONITORING DATA
            # ==================================

            fps = cap.get(cv2.CAP_PROP_FPS)

            if fps <= 0:
                fps = 25

            video_time = (
                st.session_state.frame_number / fps
            )

            st.session_state.report.append({

                "Frame": st.session_state.frame_number,

                "Time (seconds)": round(
                    video_time, 2
                ),

                "People": current_count,

                "Entry": st.session_state.entry,

                "Exit": st.session_state.exit,

                "Density": density

            })

            # ==================================
            # LIVE STATISTICS
            # ==================================

            st.subheader("📊 Crowd Statistics")

            col1, col2, col3, col4 = st.columns(4)

            col1.metric(
                "Current People",
                current_count
            )

            col2.metric(
                "Total Entry",
                st.session_state.entry
            )

            col3.metric(
                "Total Exit",
                st.session_state.exit
            )

            col4.metric(
                "Crowd Density",
                density
            )

            # ==================================
            # ALERT SYSTEM
            # ==================================

            if density == "HIGH":

                st.error(
                    "🚨 HIGH CROWD DENSITY DETECTED!"
                )

            elif density == "MEDIUM":

                st.warning(
                    "⚠️ Medium crowd density detected."
                )

            else:

                st.success(
                    "✅ Crowd density is low."
                )

            # ==================================
            # DISPLAY VIDEO
            # ==================================

            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            st.image(
                rgb_frame,
                channels="RGB",
                use_container_width=True
            )

            st.caption(
                f"Frames processed: "
                f"{st.session_state.frame_number}"
            )

        elif st.session_state.status == "paused":

            st.warning(
                "Video paused. Click Resume to continue."
            )

        elif st.session_state.status == "stopped":

            st.info(
                "Monitoring stopped. Click Start to process the video."
            )

    monitoring_panel()

    # ==========================================
    # 9. ANALYTICS SUMMARY AND REPORTS
    # ==========================================

    if st.session_state.report:

        st.divider()

        report_df = pd.DataFrame(
            st.session_state.report
        )

        st.subheader("📊 Crowd Analytics Summary")

        # Calculate statistics

        total_frames = len(report_df)

        average_people = round(
            report_df["People"].mean(),
            2
        )

        maximum_people = int(
            report_df["People"].max()
        )

        minimum_people = int(
            report_df["People"].min()
        )

        monitoring_duration = round(
            report_df["Time (seconds)"].iloc[-1],
            2
        )

        high_frames = (
            report_df["Density"] == "HIGH"
        ).sum()

        high_density_percentage = round(
            (high_frames / total_frames) * 100,
            2
        ) if total_frames > 0 else 0

        # First row of cards

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Maximum People",
            maximum_people
        )

        col2.metric(
            "Average People",
            average_people
        )

        col3.metric(
            "Minimum People",
            minimum_people
        )

        # Second row of cards

        col4, col5, col6 = st.columns(3)

        col4.metric(
            "Total Entries",
            st.session_state.entry
        )

        col5.metric(
            "Total Exits",
            st.session_state.exit
        )

        col6.metric(
            "High Density Time",
            f"{high_density_percentage}%"
        )

        st.caption(
            f"Monitoring duration: {monitoring_duration} seconds | "
            f"Processed frames: {total_frames}"
        )

        # ==================================
        # 10. CROWD ANALYTICS CHART
        # ==================================

        st.subheader("📈 Crowd Analytics")

        st.line_chart(
            report_df.set_index(
                "Time (seconds)"
            )["People"],
            x_label="Video Time (seconds)",
            y_label="Detected People"
        )

        # ==================================
        # 11. MONITORING REPORT
        # ==================================

        st.subheader("📋 Monitoring Report")

        st.dataframe(
            report_df.tail(10),
            use_container_width=True
        )

        # ==================================
        # 12. DOWNLOAD CSV REPORT
        # ==================================

        csv_data = report_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "📥 Download Crowd Monitoring Report",
            data=csv_data,
            file_name="crowd_monitoring_report.csv",
            mime="text/csv",
            use_container_width=True
        )

        # ==================================
        # 13. FINAL STATISTICS
        # ==================================

        st.subheader("📌 Final Monitoring Statistics")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Maximum People Detected",
            maximum_people
        )

        c2.metric(
            "Average Crowd",
            average_people
        )

        c3.metric(
            "Monitoring Duration",
            f"{monitoring_duration} sec"
        )

# ==========================================
# 14. FOOTER
# ==========================================

st.divider()

st.caption(
    "Smart Crowd Monitoring System | "
    "Python + YOLOv8s + ByteTrack + OpenCV + Streamlit"
)
