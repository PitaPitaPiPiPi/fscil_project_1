import numpy as np
import h5py
import torch

def load_h5(h5_filename):
    """ HDF5ファイルからデータを読み込む """
    f = h5py.File(h5_filename, 'r')
    data = f['data'][:]
    label = f['label'][:]
    f.close()
    return (data, label)

def pc_normalize(pc):
    """ 点群を単位球に正規化する """
    centroid = np.mean(pc, axis=0)
    pc = pc - centroid
    m = np.max(np.sqrt(np.sum(pc**2, axis=1)))
    pc = pc / m
    return pc

def farthest_point_sample(point, npoint):
    """
    Farthest Point Sampling (FPS) を実装する。
    point: (N, 3) の点群データ
    npoint: サンプリングする点の数
    """
    N, D = point.shape
    xyz = point
    centroids = np.zeros((npoint,))
    distance = np.ones((N,)) * 1e10
    farthest = np.random.randint(0, N)
    for i in range(npoint):
        centroids[i] = farthest
        centroid = xyz[farthest, :]
        dist = np.sum((xyz - centroid) ** 2, -1)
        mask = dist < distance
        distance[mask] = dist[mask]
        farthest = np.argmax(distance, -1)
    point = point[centroids.astype(np.int32)]
    return point

class PointCloudPreprocessor:
    """
    点群の前処理（正規化、サンプリング）を行うクラス。
    """
    def __init__(self, num_points=1024, normalize=True):
        self.num_points = num_points
        self.normalize = normalize

    def __call__(self, pc):
        """
        pc: (N, 3) のNumpy配列
        """
        if self.normalize:
            pc = pc_normalize(pc)
        
        # FPSでサンプリング
        if pc.shape[0] > self.num_points:
            pc = farthest_point_sample(pc, self.num_points)
        else:
            # 点が足りない場合はリピート
            indices = np.random.choice(pc.shape[0], self.num_points, replace=True)
            pc = pc[indices]
            
        return torch.from_numpy(pc).float()