import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

class Skeleton2Gesture(nn.Module):
    def __init__(self, inp_dim, n_classes):
        super(Skeleton2Gesture, self).__init__()

        hidden_size = 128
        self.dnn = nn.Sequential(
            nn.Linear(inp_dim, hidden_size),
            nn.ReLU(), nn.Dropout(.25),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(), nn.Dropout(.25),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(), nn.Dropout(.25),
            nn.Linear(hidden_size, n_classes)
        )

    def forward(self, x):
        y = x
        y = self.dnn(y)
        return y


class Skeleton2Action(nn.Module):
    def __init__(self, inp_dim, nclasses, nattributes, averaging=True):
        super(Skeleton2Action, self).__init__()

        hidden_size = 256
        self.averaging = averaging

        self.static = Skeleton2Gesture(24, 11)
        #self.static_fc = nn.Sequential(
        #    nn.Linear(11, hidden_size), nn.ReLU(),
        #    nn.Linear(hidden_size, inp_dim),
        #)

        #self.encoder_rec = nn.GRU(inp_dim, hidden_size,
        #                          num_layers=4, dropout=0.1,
        #                          bidirectional=False, batch_first=True)
        self.encoder = nn.Sequential(
            nn.Conv1d(inp_dim, hidden_size, 5, 1, 2), nn.ReLU(), nn.Dropout(.1),
            nn.Conv1d(hidden_size, hidden_size, 5, 1, 2), nn.ReLU(), nn.Dropout(.1),
            nn.Conv1d(hidden_size, hidden_size, 5, 1, 2), nn.ReLU(), nn.Dropout(.1),
            #nn.Conv1d(hidden_size, hidden_size, 5, 1, 2), nn.ReLU(), nn.Dropout(.1),
            #nn.Conv1d(hidden_size, hidden_size, 5, 1, 2), nn.ReLU(), nn.Dropout(.1),
            nn.AdaptiveMaxPool1d([1])
        )



        self.attribute_classifier = nn.Sequential(
            #nn.Linear(hidden_size + 11, hidden_size), nn.ReLU(),
            nn.Linear(hidden_size, hidden_size), nn.ReLU(),
            nn.Linear(hidden_size, nattributes),
            #nn.Linear(hidden_size, nattributes + 1),
        )

        self.frame_weights = nn.Sequential(
            nn.Linear(hidden_size, hidden_size), nn.ReLU(),
            #nn.Linear(hidden_size + 11, 1),
            nn.Linear(hidden_size, 1),
        )

        self.action_classifier = nn.Sequential(
            #nn.Linear(hidden_size, hidden_size), nn.ReLU(),
            #nn.Linear(hidden_size + 11, nclasses),
            nn.Linear(nattributes + 11, hidden_size), nn.ReLU(),
            nn.Linear(hidden_size, nclasses),
        )


    def forward(self, x_dfeats, x_hfeats):

        y_h = self.static(x_hfeats).detach()
        y_static = y_h.sigmoid().max(dim=2)[0].max(dim=1)[0]


        y = x_dfeats.permute(0, 1, 3, 4, 2).reshape(-1, x_dfeats.size(4), x_dfeats.size(2))
        y = self.encoder(y)
        y_feat = y.view(x_dfeats.size(0), x_dfeats.size(1), x_dfeats.size(3), -1).max(dim=2)[0] #.mean(dim=2) #[0]

        #y = x_dfeats.view(x_dfeats.size(0) * x_dfeats.size(1), x_dfeats.size(2), x_dfeats.size(3)*x_dfeats.size(4)).permute(0, 2, 1)
        #y = self.encoder(y)
        #y_feat = y.view(x_dfeats.size(0), x_dfeats.size(1), -1)

        #y = self.encoder_rec(x_dfeats.view(-1, x_dfeats.size(-2), x_dfeats.size(-1)))[0]
        #y = self.encoder(x_dfeats.view(-1, x_dfeats.size(-2), x_dfeats.size(-1)).permute(0, 2, 1))
        #y_feat = y.view(x_dfeats.size(0), x_dfeats.size(1), -1)

        y_attributes = self.attribute_classifier(y_feat)
        #y_action = self.action_classifier(y_feat)

        if self.averaging:
            y_weights = self.frame_weights(y_feat).sigmoid()

            y_attributes = (y_attributes * y_weights).sum(dim=1) / (y_weights.sum(dim=1) + 1e-10)
            #y_action = (y_action * y_weights).sum(dim=1) / (y_weights.sum(dim=1) + 1e-10)
            #y_static = (y_static * y_weights).sum(dim=1) / (y_weights.sum(dim=1) + 1e-10)
        else:
            y_attributes = y_attributes.mean(dim=1)
            #y_action = y_action.mean(dim=1)
            #y_static = y_static.max(dim=1)[0]

        y_action = self.action_classifier(torch.cat([y_attributes.sigmoid(), y_static], dim=-1))

        return y_action, y_attributes, y_static

class Skeleton2Action(nn.Module):
    def __init__(self, inp_dim, nclasses, nattributes, averaging=True):
        super(Skeleton2Action, self).__init__()

        hidden_size = 256
        self.averaging = averaging

        self.static = Skeleton2Gesture(24, 11)
        #self.static_fc = nn.Sequential(
        #    nn.Linear(11, hidden_size), nn.ReLU(),
        #    nn.Linear(hidden_size, inp_dim),
        #)

        #self.encoder_rec = nn.GRU(inp_dim, hidden_size,
        #                          num_layers=4, dropout=0.1,
        #                          bidirectional=False, batch_first=True)
        self.encoder = nn.Sequential(
            nn.Conv1d(inp_dim, hidden_size, 5, 1, 2), nn.ReLU(), nn.Dropout(.1),
            nn.Conv1d(hidden_size, hidden_size, 5, 1, 2), nn.ReLU(), nn.Dropout(.1),
            nn.Conv1d(hidden_size, hidden_size, 5, 1, 2), nn.ReLU(), nn.Dropout(.1),
            #nn.Conv1d(hidden_size, hidden_size, 5, 1, 2), nn.ReLU(), nn.Dropout(.1),
            #nn.Conv1d(hidden_size, hidden_size, 5, 1, 2), nn.ReLU(), nn.Dropout(.1),
            nn.AdaptiveMaxPool1d([1])
        )



        self.attribute_classifier = nn.Sequential(
            #nn.Linear(hidden_size + 11, hidden_size), nn.ReLU(),
            nn.Linear(hidden_size, hidden_size), nn.ReLU(),
            nn.Linear(hidden_size, nattributes),
            #nn.Linear(hidden_size, nattributes + 1),
        )

        self.frame_weights = nn.Sequential(
            nn.Linear(hidden_size, hidden_size), nn.ReLU(),
            #nn.Linear(hidden_size + 11, 1),
            nn.Linear(hidden_size, 1),
        )

        self.action_classifier = nn.Sequential(
            #nn.Linear(hidden_size, hidden_size), nn.ReLU(),
            #nn.Linear(hidden_size + 11, nclasses),
            nn.Linear(nattributes + 11, hidden_size), nn.ReLU(),
            nn.Linear(hidden_size, nclasses),
        )


    def forward(self, x_dfeats, x_hfeats):

        y_h = self.static(x_hfeats).detach()
        y_static = y_h.sigmoid().max(dim=2)[0].max(dim=1)[0]


        y = x_dfeats.permute(0, 1, 3, 4, 2).reshape(-1, x_dfeats.size(4), x_dfeats.size(2))
        y = self.encoder(y)
        y_feat = y.view(x_dfeats.size(0), x_dfeats.size(1), x_dfeats.size(3), -1).max(dim=2)[0] #.mean(dim=2) #[0]

        #y = x_dfeats.view(x_dfeats.size(0) * x_dfeats.size(1), x_dfeats.size(2), x_dfeats.size(3)*x_dfeats.size(4)).permute(0, 2, 1)
        #y = self.encoder(y)
        #y_feat = y.view(x_dfeats.size(0), x_dfeats.size(1), -1)

        #y = self.encoder_rec(x_dfeats.view(-1, x_dfeats.size(-2), x_dfeats.size(-1)))[0]
        #y = self.encoder(x_dfeats.view(-1, x_dfeats.size(-2), x_dfeats.size(-1)).permute(0, 2, 1))
        #y_feat = y.view(x_dfeats.size(0), x_dfeats.size(1), -1)

        y_attributes = self.attribute_classifier(y_feat)
        #y_action = self.action_classifier(y_feat)

        if self.averaging:
            y_weights = self.frame_weights(y_feat).sigmoid()

            y_attributes = (y_attributes * y_weights).sum(dim=1) / (y_weights.sum(dim=1) + 1e-10)
            #y_action = (y_action * y_weights).sum(dim=1) / (y_weights.sum(dim=1) + 1e-10)
            #y_static = (y_static * y_weights).sum(dim=1) / (y_weights.sum(dim=1) + 1e-10)
        else:
            y_attributes = y_attributes.mean(dim=1)
            #y_action = y_action.mean(dim=1)
            #y_static = y_static.max(dim=1)[0]

        y_action = self.action_classifier(torch.cat([y_attributes.sigmoid(), y_static], dim=-1))

        return y_action, y_attributes, y_static

class WSkeleton2Action(nn.Module):
    def __init__(self, inp_dim, nclasses, nattributes, averaging=True):
        super(WSkeleton2Action, self).__init__()

        hidden_size = 256
        self.averaging = averaging

        self.static = Skeleton2Gesture(24, 11)

        self.encoder = nn.Sequential(
            nn.Conv1d(inp_dim, hidden_size, 5, 1, 2), nn.ReLU(), nn.Dropout(.1),
            nn.Conv1d(hidden_size, hidden_size, 5, 1, 2), nn.ReLU(), nn.Dropout(.1),
            nn.Conv1d(hidden_size, hidden_size, 5, 1, 2), nn.ReLU(), nn.Dropout(.1),
            nn.AdaptiveMaxPool1d([1])
        )

        self.action_classifier = nn.Sequential(
            nn.Linear(hidden_size + 11, hidden_size), nn.ReLU(),
            nn.Linear(hidden_size, nclasses),
        )

        self.attribute_classifier = nn.Sequential(
            nn.Linear(hidden_size + 11, hidden_size), nn.ReLU(),
            nn.Linear(hidden_size, nattributes),
        )

        self.frame_weights = nn.Sequential(
            nn.Linear(hidden_size + 11, hidden_size), nn.ReLU(),
            nn.Linear(hidden_size, 1),
        )



    def forward(self, x_dfeats, x_hfeats):

        y_h = self.static(x_hfeats).detach()
        y_static = y_h.sigmoid().max(dim=2)[0]
        
        y = self.encoder(x_dfeats.view(-1, x_dfeats.size(-2), x_dfeats.size(-1)).permute(0, 2, 1))
        y_feat = y.view(x_dfeats.size(0), x_dfeats.size(1), -1)

        y_feat = torch.cat([y_feat, y_static], dim=-1)

        y_attributes = self.attribute_classifier(y_feat)
        y_action = self.action_classifier(y_feat)

        if self.averaging:
            y_weights = self.frame_weights(y_feat).sigmoid()

            y_attributes = (y_attributes * y_weights).sum(dim=1) / (y_weights.sum(dim=1) + 1e-10)
            y_action = (y_action * y_weights).sum(dim=1) / (y_weights.sum(dim=1) + 1e-10)
        else:
            y_attributes = y_attributes.mean(dim=1)
            y_action = y_action.mean(dim=1)

        return y_action, y_attributes, y_static.max(dim=1)[0]
