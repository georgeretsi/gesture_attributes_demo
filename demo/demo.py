import numpy as np
import cv2
import torch
from gesture_recognition_pillar_core.gesture_recognizer import GestureRecognizer

def main():
    """
    This script demonstrates how to use the GestureRecognizer class from
    gesture_recognition_pillar_core to process a video file (or webcam stream),
    annotate each frame with recognized gestures, and then write the annotated
    output to a new video file. 
    
    The script:
    1. Opens a video source (gesture_input_demo.mp4 by default).
    2. Uses the GestureRecognizer to predict gestures on each frame.
    3. Overlays text with the recognized gesture and confidence.
    4. Concatenates additional "label bars" to the frame for presentation.
    5. Writes the annotated frames to an output video (output.mp4).
    """

    # Print basic info
    print("Opening video file or camera stream...")

    # 1) Open the video file (or you could replace this path with 0 for webcam)
    cap = cv2.VideoCapture('samples/gesture_input_demo.mp4')

    # 2) Initialize the gesture recognizer
    gesture_recognizer = GestureRecognizer()

    # Retrieve the original video properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))

    # Prepare a VideoWriter for saving the annotated result
    cap_out = None

    # Frame counter (optional; just for debugging or logging)
    i_frame = 0

    # Use torch.no_grad() for inference, disabling gradient calculations
    with torch.no_grad():
        while True:
            i_frame += 1
            success, img = cap.read() 

            # If no frame is returned, we've reached the end of the video
            if not success:
                break

            # 3) Perform gesture recognition on the current frame
            predictions_dic = gesture_recognizer.predict(img)

            # The 'img' key in predictions_dic is the annotated frame 
            # with drawn MediaPipe hand landmarks
            img = predictions_dic['img']

            # Optional: flip the frame horizontally (common for camera use)
            # If you want to keep the original orientation, remove or comment out
            img = img[:, ::-1]

            # Prepare "label bars" at the top and bottom of the frame
            height, width, _ = img.shape
            label_bar = np.zeros([height // 10, width, 3], dtype='uint8') + 255
            time_bar = np.zeros([height // 10, width, 3], dtype='uint8') + 255

            # 4) Overlay the recognized gesture on the bottom label_bar
            if predictions_dic['prediction'] is not None:
                prediction, confidence = predictions_dic['prediction'], predictions_dic['confidence']
                cv2.putText(label_bar,
                            f"{prediction}: {confidence:.2f}",
                            (0, int(height / 16)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (255, 0, 0),
                            2)
            else:
                cv2.putText(label_bar,
                            'Prediction: No Gesture',
                            (0, int(height / 16)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0, 0, 0),
                            2)

            # 5) Concatenate the top bar + frame + bottom label bar
            annotated_img = np.concatenate((time_bar, img, label_bar), axis=0)

            # Initialize the VideoWriter if this is the first frame
            if cap_out is None:
                cap_out = cv2.VideoWriter(
                    'output.mp4',
                    cv2.VideoWriter_fourcc(*'mp4v'),
                    fps,
                    (annotated_img.shape[1], annotated_img.shape[0])
                )

            # Write the annotated frame to the output video
            cap_out.write(annotated_img)

        # 6) Release resources after the loop ends
        cap.release()
        cap_out.release()

if __name__ == '__main__':
    main()
