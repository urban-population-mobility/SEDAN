
import os
from random import shuffle, choice

import numpy as np

import torch
import dgl
import torch
from dgl.data import DGLDataset
import dgl

from tqdm import tqdm

from utils.tool import *
from collections import deque
from random import shuffle
from collections import deque
from random import shuffle

def prepare_data(config):
    if config["skew_norm"] == "none":
        OD_normer = None_transformer()
    elif config["skew_norm"] == "log":
        OD_normer = Log_transformer()
    elif config["skew_norm"] == "boxcox":
        OD_normer = BoxCox_transformer()
    else:
        raise Exception("Unknown skew_norm type")

    cities = os.listdir(config["data_path"])
    if config["shuffle_cities"] == 1:
        shuffle(cities)

    # load data
    print("***************** load data *****************")
    data = []
    for city in tqdm(cities):
        one = {
            "GEOID": city,
            "nfeat": np.concatenate(
                (np.load(config["data_path"] + city + "/demos.npy"), np.load(config["data_path"] + city + "/pois.npy")),
                axis=1),
            "dis": np.load(config["data_path"] + city + "/dis.npy"),
            "od": OD_normer.fit_transform(np.load(config["data_path"] + city + "/od.npy")),
            "adj": np.load(config["data_path"] + city + "/adj.npy")

        }

        for i in range(one["od"].shape[0]):
            one["od"][i, i] = 0
            one["adj"][i, i] = 0

        data.append(one)

    print("  ** constructing dataset...", end="")
    train, valid, test = split_data_intoTVT(data, config)
    print("done")

    # normalization
    print("  ** normalizing dataset...", end="")
    if config["attr_MinMax"] == 1:
        scaler_feat = MinMaxer(np.concatenate([x["nfeat"] for x in train], axis=0))
        for i, nfeat in enumerate([x["nfeat"] for x in train]):
            train[i]["nfeat"] = scaler_feat.transform(nfeat)
        for i, nfeat in enumerate([x["nfeat"] for x in valid]):
            valid[i]["nfeat"] = scaler_feat.transform(nfeat)
        for i, nfeat in enumerate([x["nfeat"] for x in test]):
            test[i]["nfeat"] = scaler_feat.transform(nfeat)
        scaler_dis = MinMaxer(np.concatenate([x["dis"].reshape([-1, 1]) for x in train], axis=0))
        for i, dis in enumerate([x["dis"] for x in train]):
            train[i]["dis"] = scaler_dis.transform(dis.reshape([-1, 1])).reshape([dis.shape[0], dis.shape[1]])
        for i, dis in enumerate([x["dis"] for x in valid]):
            valid[i]["dis"] = scaler_dis.transform(dis.reshape([-1, 1])).reshape([dis.shape[0], dis.shape[1]])
        for i, dis in enumerate([x["dis"] for x in test]):
            test[i]["dis"] = scaler_dis.transform(dis.reshape([-1, 1])).reshape([dis.shape[0], dis.shape[1]])
    else:
        scaler_feat = None
        scaler_dis = None

    if config["od_MinMax"] == 1:
        scaler_od = MinMaxer(np.concatenate([x["od"].reshape([-1, 1]) for x in train], axis=0))
        for i, od in enumerate([x["od"] for x in train]):
            train[i]["od"] = scaler_od.transform(od.reshape([-1, 1])).reshape([od.shape[0], od.shape[1]])
        for i, od in enumerate([x["od"] for x in valid]):
            valid[i]["od"] = scaler_od.transform(od.reshape([-1, 1])).reshape([od.shape[0], od.shape[1]])
        for i, od in enumerate([x["od"] for x in test]):
            test[i]["od"] = scaler_od.transform(od.reshape([-1, 1])).reshape([od.shape[0], od.shape[1]])
    else:
        scaler_od = None
    scalers = {
        "feat": scaler_feat,
        "dis": scaler_dis,
        "od": scaler_od,
        "od_normer": OD_normer,
    }
    print("done")

    return data, train, valid, test, scalers


class MyDataset(DGLDataset):
    def __init__(self, data, config, Type):
        self.config = config
        self.data = data
        self.type = Type
        self.size_cache = []
        super(MyDataset, self).__init__(name="OD_graph_dataset")

    def process(self):
        self.GEOIDs = []
        self.graphs = []
        self.dises = []
        self.ods = []
        self.adjs = []
        for one in self.data:
            self.GEOIDs.append(one["GEOID"])


            edge_indices = one["adj"].nonzero()
            g = dgl.graph((edge_indices[0], edge_indices[1]), num_nodes=one["adj"].shape[0])


            g.ndata["demo"] = torch.FloatTensor(one["nfeat"])

            self.graphs.append(g)
            self.dises.append(torch.FloatTensor(one["dis"]))
            self.ods.append(torch.FloatTensor(one["od"]))
            self.adjs.append(torch.FloatTensor(one["adj"]))


            self.size_cache.append(one["dis"].shape[0])

    def get_size(self, index):

        return self.size_cache[index]

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, index):
        if self.type != "train":
            return self.GEOIDs[index], self.graphs[index], self.dises[index], self.ods[index], self.adjs[index]

        if self.config["pert_node"] == 1:
            geoid = self.GEOIDs[index]
            graph = self.graphs[index]
            dis = self.dises[index]
            od = self.ods[index]
            adj = self.adjs[index]

            graph, dis, od, adj = permut_nodes_order(graph, dis, od, adj)
            return geoid, graph, dis, od, adj
        else:
            return self.GEOIDs[index], self.graphs[index], self.dises[index], self.ods[index], self.adjs[index]


class MyBatchSampler:
    def __init__(self, dataset, batch_size, max_value):
        self.dataset = dataset
        self.batch_size = batch_size
        self.max_value = max_value


        self._validate_config()

    def _validate_config(self):


        max_item_size = max(self.dataset.get_size(i) for i in range(len(self.dataset)))


    def __iter__(self):

        indices = list(range(len(self.dataset)))
        shuffle(indices)
        indices = deque(indices)

        while indices:
            batch = []
            current_sum = 0


            while indices and len(batch) < self.batch_size:
                index = indices.popleft()
                item_size = self.dataset.get_size(index)


                if item_size > self.max_value:

                    continue


                if current_sum + item_size <= self.max_value:
                    batch.append(index)
                    current_sum += item_size
                else:

                    indices.appendleft(index)
                    break


            if batch:
                yield batch

    def __len__(self):

        indices = list(range(len(self.dataset)))
        shuffle(indices)
        total_batches = 0
        current_sum = 0
        batch_size = 0

        for index in indices:
            item_size = self.dataset.get_size(index)


            if item_size > self.max_value:
                continue

            if current_sum + item_size <= self.max_value and batch_size < self.batch_size:
                current_sum += item_size
                batch_size += 1
            else:
                total_batches += 1
                current_sum = item_size
                batch_size = 1

        if batch_size > 0:
            total_batches += 1

        return total_batches
