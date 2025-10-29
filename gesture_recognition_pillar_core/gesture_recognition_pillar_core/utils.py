import numpy as np
import torch
import torch.nn.functional as F
import mediapipe as mp
from scipy.interpolate import interp1d

SOFTMAX_THRES = 0
HISTORY_LOGIT = True
REFINE_OUTPUT = True
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
mp_hands = mp.solutions.hands


class pstruct:
    def __init__(self, x, y, z):
        self.x = x
        self.y = y
        self.z = z

def vector2pstruct(points):
    point_struct = []
    for point in points.reshape(21, 3):
        point_struct += [pstruct(point[0], point[1], point[2])]

    return point_struct
def cos_similarity(a, b, c, d):

    inner = (a.x - b.x) * (c.x - d.x) + \
            (a.y - b.y) * (c.y - d.y) + \
            (a.z - b.z) * (c.z - d.z)

    d1 = norm(a, b)
    d2 = norm(c, d)

    return inner / (d1 * d2 + 1e-10)

def norm(a, b):
    return np.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (a.z - b.z) ** 2)


####################################
# augmentation functions for sequence of skeletons


from scipy.spatial.transform import Rotation as R

USE_SKELETON=True

def temporal_speed(ids, seq_of_points, speed=None):

    if speed is None:
        speed = np.random.uniform(.75, 1.25)

    nids = np.asarray(ids) / speed
    max_id = int(max(nids))

    interp_f = interp1d(nids, seq_of_points[ids], fill_value='extrapolate', axis=0)
    tranfromed_sequence = interp_f(range(max_id))

    return tranfromed_sequence

def basic_hand_features(landmarks):

    # global direction
    tn = norm(landmarks[17], landmarks[5])
    gdir = [(landmarks[17].x - landmarks[5].x)/tn,
            (landmarks[17].y - landmarks[5].y)/tn,
            (landmarks[17].z - landmarks[5].z)/tn]

    # thumb
    thumb_f = cos_similarity(landmarks[4], landmarks[2], landmarks[2], landmarks[0])
    # index
    index_f = cos_similarity(landmarks[8], landmarks[5], landmarks[5], landmarks[0])
    # middle
    middle_f = cos_similarity(landmarks[12], landmarks[9], landmarks[9], landmarks[0])
    # ring
    ring_f = cos_similarity(landmarks[16], landmarks[13], landmarks[13], landmarks[0])
    # pinky
    pinky_f = cos_similarity(landmarks[20], landmarks[17], landmarks[17], landmarks[0])

    # inner finger angles:
    thumb_index_f = cos_similarity(landmarks[4], landmarks[2], landmarks[8], landmarks[5])
    #thumb_middle_f = cos_similarity(landmarks[4], landmarks[2], landmarks[12], landmarks[9])
    #thumb_ring_f = cos_similarity(landmarks[4], landmarks[2], landmarks[16], landmarks[13])
    #thumb_pinky_f = cos_similarity(landmarks[4], landmarks[2], landmarks[20], landmarks[17])

    index_middle_f = cos_similarity(landmarks[8], landmarks[5], landmarks[12], landmarks[9])
    middle_ring_f = cos_similarity(landmarks[12], landmarks[9], landmarks[16], landmarks[13])
    ring_pinky_f = cos_similarity(landmarks[16], landmarks[13], landmarks[20], landmarks[17])


    # relative distances
    thumb_index_rd = [norm(landmarks[4], landmarks[8]) / norm(landmarks[1], landmarks[5]),
                      norm(landmarks[3], landmarks[7]) / norm(landmarks[1], landmarks[5]),
                      norm(landmarks[2], landmarks[6]) / norm(landmarks[1], landmarks[5])]
    index_middle_rd = [norm(landmarks[8], landmarks[12]) / norm(landmarks[5], landmarks[9]),
                       norm(landmarks[7], landmarks[11]) / norm(landmarks[5], landmarks[9]),
                       norm(landmarks[6], landmarks[10]) / norm(landmarks[5], landmarks[9])]


    # thumb full
    thumb_full = [cos_similarity(landmarks[4], landmarks[3], landmarks[3], landmarks[2]),
                  cos_similarity(landmarks[3], landmarks[2], landmarks[2], landmarks[1])]

    index_full = [cos_similarity(landmarks[8], landmarks[7], landmarks[7], landmarks[6]),
                  cos_similarity(landmarks[7], landmarks[6], landmarks[6], landmarks[5])]

    middle_full = [cos_similarity(landmarks[12], landmarks[11], landmarks[11], landmarks[10]),
                   cos_similarity(landmarks[11], landmarks[10], landmarks[10], landmarks[9])]

    relative_feats = [thumb_f, index_f, middle_f, ring_f, pinky_f,
                      #thumb_index_f, thumb_middle_f, thumb_ring_f, thumb_pinky_f,
                      thumb_index_f, index_middle_f, middle_ring_f, ring_pinky_f] + \
                      thumb_index_rd + index_middle_rd

    return gdir + relative_feats + thumb_full + index_full + middle_full

def preprocess_skeleton(hpoints):
    # hpoints : skeleton sequence input
    # convert and normalize keypoints
    valid_ids = [i for i, hpoint in enumerate(hpoints) if hpoint[0] is not None]
    Kseg, Nseq = 8, 15
    if len(valid_ids) > 3:
        vid = valid_ids[0]
        gref_point = hpoints[vid][0][0].landmark[0]
        gref_dist = norm(hpoints[vid][0][0].landmark[5], hpoints[vid][0][0].landmark[0]) + 1e-5

        normalized_seq = np.zeros((len(hpoints), 21 * 3))
        for i, hpoint in enumerate(hpoints):
            if hpoint[0] is not None:
                feats = []
                for lm in hpoint[0][0].landmark:
                    feats += [(lm.x - gref_point.x) / gref_dist,
                              (lm.y - gref_point.y) / gref_dist,
                              (lm.z - gref_point.z) / gref_dist]

                normalized_seq[i] = np.asarray(feats)
        normalized_seq = temporal_speed(valid_ids, normalized_seq, 1.0)
        hfeats = np.zeros((normalized_seq.shape[0] - 1, 24))
        for i in range(1, normalized_seq.shape[0]):
            feat = normalized_seq[i]
            if np.abs(feat).sum() > 0:
                hfeats[i - 1] = basic_hand_features(vector2pstruct(feat))

        feats = normalized_seq
        dfeats = feats[1:] - feats[:-1]
        dfeats = np.concatenate([dfeats, feats[1:]], axis=1)

        dfeats = np.expand_dims(dfeats,0)
        hfeats = np.expand_dims(hfeats,0)

        # '''
        # further break hand points to finger !
        pfeats = dfeats[..., :63].reshape(dfeats.shape[:-1] + (21, 3))  # position
        ufeats = dfeats[..., 63:].reshape(dfeats.shape[:-1] + (21, 3))  # speed

        thumb = np.concatenate([pfeats[:, :, 1:5], ufeats[:, :, 1:5]], axis=-1).reshape(
            dfeats.shape[:-1] + (-1,))
        index = np.concatenate([pfeats[:, :, 5:9], ufeats[:, :, 5:9]], axis=-1).reshape(
            dfeats.shape[:-1] + (-1,))
        middle = np.concatenate([pfeats[:, :, 9:13], ufeats[:, :, 9:13]], axis=-1).reshape(
            dfeats.shape[:-1] + (-1,))
        ring = np.concatenate([pfeats[:, :, 13:17], ufeats[:, :, 13:17]], axis=-1).reshape(
            dfeats.shape[:-1] + (-1,))
        pinky = np.concatenate([pfeats[:, :, 17:21], ufeats[:, :, 17:21]], axis=-1).reshape(
            dfeats.shape[:-1] + (-1,))

        dfeats = np.stack([thumb, index, middle, ring, pinky], axis=-2)
        # '''

        dfeats = torch.Tensor(dfeats)
        hfeats = torch.Tensor(hfeats)
    else:
        dfeats = torch.zeros(1, 15, 5, 24)
        hfeats = torch.zeros(1, 15, 24)
        return None, None

    keypoints = (dfeats.unsqueeze(0), hfeats.unsqueeze(0))

    return keypoints
