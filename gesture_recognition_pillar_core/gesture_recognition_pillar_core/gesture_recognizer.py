from .models import Skeleton2Action
import torch
import csv
import mediapipe as mp
import cv2
from .utils import preprocess_skeleton
import torch.nn.functional as F
import pkg_resources
import numpy as np

mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
mp_hands = mp.solutions.hands

class GestureRecognizer(object):
    def __init__(self):
        self.categories = [
        "Move Hand Left",
        "Move Hand Right",
        "Move Hand Up",
        "Move Hand Down",
        "Move Two Fingers Left",
        "Move Two Fingers Right",
        "Move Two Fingers Up",
        "Move Two Fingers Down",
        "Click Index Finger",
        "Call Someone",
        "Open Hand",
        "Shaking Hand",
        "Show Index Finger",
        "Show Two Fingers",
        "Show Three Fingers",
        "Push Hand Up",
        "Push Hand Down",
        "Push Hand out",
        "Push Hand In",
        "Rotate Fingers CW",
        "Rotate Fingers CCW",
        "Push Two Fingers Away",
        "Close Hand Two Times",
        "Thumbs Up",
        "Okay Gesture"
        ]

        models_path = pkg_resources.resource_filename(
            'gesture_recognition_pillar_core',  # Top-level package name
            'models'     # Relative path to the default model
        )

        attributes_path = pkg_resources.resource_filename(
            'gesture_recognition_pillar_core',  # Top-level package name
            'attributes'     # Relative path to the default model
        )

        cp = torch.load(f"{models_path}/skeleton2action_fnl3_merged.pt")
        self.skeleton_model = Skeleton2Action(2 * 4 * 3 + 0 * 24, 27, 16)

        self.skeleton_model.load_state_dict(cp)

        self.skeleton_model.eval()

        self.mediapipe_hands = mp_hands.Hands(
            model_complexity=1,
            static_image_mode=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.9) 


        classes2attributes_dict = {}
        attributes_names = []
        with open(f'{attributes_path}/bonsapps_classes2actions.csv', newline='') as csvfile:
            csvreader = csv.reader(csvfile, delimiter=';')
            rows = list(csvreader)
            attributes_names += rows[0][2:]
            for row in rows[1:]:
                # print(row)
                activity_name = row[1]
                attr = [float(t) for t in row[2:]] 
                classes2attributes_dict.update({activity_name: attr})

        # classes2directions_dict = {}
        with open(f'{attributes_path}/bonsapps_classes2directions.csv', newline='') as csvfile:
            csvreader = csv.reader(csvfile, delimiter=';')
            rows = list(csvreader)
            attributes_names += rows[0][2:-1]
            for row in rows[1:]:
                # print(row)
                activity_name = row[1]
                attr = [float(t) for t in row[2:]] 
                attr = attr[:-1]
                classes2attributes_dict[activity_name] = classes2attributes_dict[activity_name] + attr

        # classes2static_dict = {}
        with open(f'{attributes_path}/bonsapps_classes2static.csv', newline='') as csvfile:
            csvreader = csv.reader(csvfile, delimiter=';')
            rows = list(csvreader)
            attributes_names += rows[0][2:-1]
            for row in rows[1:]:
                activity_name = row[1]
                attr = [float(t) for t in row[2:]]
                attr = attr[:-1]
                classes2attributes_dict[activity_name] = classes2attributes_dict[activity_name] + attr

        from enum import Enum
        class Activity(Enum):
            """Enum containing the activities of the dataset"""
            fnl_closed_fist = 'fnl_closed_fist'
            fnl_L_sign = 'fnl_L_sign'
            fnl_hang_loose = 'fnl_hang_loose'
            fnl_middle_finger = 'fnl_middle_finger'
            fnl_ok_sign = 'fnl_ok_sign'
            fnl_open_hand = 'fnl_open_hand'
            fnl_peace_sign = 'fnl_peace_sign'
            fnl_pointing_forefinger = 'fnl_pointing_forefinger'
            fnl_pointing_two_fingers = 'fnl_pointing_two_fingers'
            fnl_thumb_up = 'fnl_thumb_up'
            fnl_thumb_down = 'fnl_thumb_down'
            fnl_reaching_towards_HMI_with_forefinger = 'fnl_reaching_towards_HMI_with_forefinger'
            fnl_reaching_towards_HMI_with_two_fingers = 'fnl_reaching_towards_HMI_with_two_fingers'
            fnl_reaching_towards_HMI_with_hand = 'fnl_reaching_towards_HMI_with_hand'
            fnl_rotation_of_the_forefinger_clock_wise = 'fnl_rotation_of_the_forefinger_clock_wise'
            fnl_rotation_of_the_forefinger_counter_clock_wise = 'fnl_rotation_of_the_forefinger_counter_clock_wise'
            fnl_rotation_of_the_two_fingers_clock_wise = 'fnl_rotation_of_the_two_fingers_clock_wise'
            fnl_rotation_of_the_two_fingers_counter_clock_wise = 'fnl_rotation_of_the_two_fingers_counter_clock_wise'
            fnl_single_click_with_forefinger = 'fnl_single_click_with_forefinger'
            fnl_single_click_with_two_fingers = 'fnl_single_click_with_two_fingers'
            fnl_thumb_to_the_left = 'fnl_thumb_to_the_left'
            fnl_thumb_to_the_right = 'fnl_thumb_to_the_right'


        self.classes_show = ["Closed First", "L Sign", "Hang Loose", "Middle Finger", "Ok Sign", "Open Hand", "Peace Sign", "Pointing Forefinger",
                        "Pointing Two Fingers", "Thumb Up", "Thumb Down", "Reaching HMI forefinger", "Reaching HMI two fingers",
                        "Reaching HMI hand", "Rotation forefinger CW", "Rotation forefinger CCW", "Rotation two fingers CW", "Rotation two fingers CCW",
                        "Single Click Forefinger", "Single Click Two Fingers", "Thumb to left", "Thumb to right"]

        used_classes =[activity.name for activity in Activity]

        labels2gestures, gestures2labels = {}, {}
        for i, class_name in enumerate(used_classes):
            labels2gestures.update({i:class_name})
            gestures2labels.update({class_name: i})


        self.ref_attributes = torch.zeros((len(labels2gestures), len(attributes_names)))
        for i in range(len(labels2gestures)):
            self.ref_attributes[i] = torch.Tensor(classes2attributes_dict['_'.join(labels2gestures[i].split('_')[1:])])


        self.keypoints = [] # list that keeps the keypoints of the last 16 frames to infer gesture

    def predict(self, img):

        img.flags.writeable = False
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = self.mediapipe_hands.process(img)
        # Draw the hand annotations on the image.
        img.flags.writeable = True
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    img,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing_styles.get_default_hand_landmarks_style(),
                    mp_drawing_styles.get_default_hand_connections_style())
                break

        

        # print(len(keypoints),'len')
        if len(self.keypoints) == 16:
            self.keypoints.pop(0)
            self.keypoints[1] = [None, None, None]
            self.keypoints[2] = [None, None, None]
            self.keypoints[3] = [None, None, None]
            self.keypoints[4] = [None, None, None]

        self.keypoints.append(
            [results.multi_hand_landmarks, results.multi_hand_world_landmarks, results.multi_handedness])
        
        prediction = None
        confidence = None
        if len(self.keypoints) == 16:
            dfeats, hfeats = preprocess_skeleton(self.keypoints)
            # print(dfeats, hfeats)
            if dfeats is None or hfeats is None:
                pass
            else:
                pclasses, attributes, static_attrs = self.skeleton_model(dfeats, hfeats)

                attributes = attributes.sigmoid()
                attributes = torch.cat([attributes, static_attrs], dim=-1) - .5
                predictions = F.cosine_similarity(attributes.repeat(self.ref_attributes.size(0), 1),
                                                    self.ref_attributes).view(1, -1).topk(3)#


                prediction = self.classes_show[predictions[1][0][0].item()] 
                confidence = predictions[0][0][0].item()

        # convert keypoints to numpy array
        out_keypoints = []
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks[:1]: # only the first hand
                for lm in hand_landmarks.landmark:
                    out_keypoints.append(lm.x*img.shape[1])
                    out_keypoints.append(lm.y*img.shape[0])
                    out_keypoints.append(lm.z)
            out_keypoints = np.array(out_keypoints).reshape(-1, 3)
        else:
            out_keypoints = None

        return {
            'prediction': prediction,
            'confidence': confidence,
            'keypoints': out_keypoints, 
            'img': img,
        }
