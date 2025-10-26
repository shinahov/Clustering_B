import sys
import socket
import json
import pandas as pd
from sklearn.decomposition import PCA
import numpy as np
import os
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.preprocessing import LabelEncoder




def vec_to_b_function(coeffs):

    pairs = [f"{i+1} |-> {val}" for i, val in enumerate(coeffs)]
    return "{" + ", ".join(pairs) + "}"


def points_set_b_format(X):
    elems = [vec_to_b_function(row) for row in X]
    return "{" + ", ".join(elems) + "}"


def point_map_b_format(X):
    entries = [f"{i+1} |-> {vec_to_b_function(row)}" for i, row in enumerate(X)]
    return "{" + ", ".join(entries) + "}"


def centroid_map_b_format(centroids):
    entries = [f"{i+1} |-> {vec_to_b_function(c)}" for i, c in enumerate(centroids)]
    return "{" + ", ".join(entries) + "}"




def read_line(sock):
    out = []
    while True:
        c = sock.recv(1).decode('utf-8')
        if c == '\n':
            break
        out.append(c)
    return ''.join(out)


def log(client_socket):
    path = os.path.join(os.getcwd(), "log.txt")
    response = read_line(client_socket)
    with open(path, "a", encoding="utf-8") as f:
        f.write("response: " + response + "\n")





def initialize(client_socket, D, b_format_points, centroid_map_b, k, point_mapping, color_map):

    b_format_color_map = "{" + ", ".join(f"{key} |-> \"{val}\"" for key, val in color_map.items()) + "}"
    predicate = (
        f"D = {D} & "
        f"DIM = 1..{D} & "
        f"NUMBER_CENTROIDS = {k} & "
        f"POINTS = {b_format_points} & "
        f"CLUSTERS = 1..{k} & "
        f"CENTROID_MAP = {centroid_map_b} & "
        f"POINT_MAP = {point_mapping} & "
        f"CLUSTER_ALLOCATION = {{}} & "
        f"CLUSTER_COLOR_MAP = {b_format_color_map} & "
        f"mode = COMPUTE_CLUSTERS"
    )
    print(predicate)

    response = json.dumps({
        'op': '$initialise_machine',
        'delta': 0,
        'predicate': predicate,
        'done': False
    }) + "\n"
    client_socket.sendall(response.encode('utf-8'))


def simple_color_map(k):
    base = ["blue", "red", "green", "orange", "purple", "brown", "cyan", "magenta", "lime", "gold"]
    return {i: base[(i-1) % len(base)] for i in range(1, k+1)}


def assign_points_to_clusters(client_socket):
    _ = json.loads(read_line(client_socket))
    response = json.dumps({
        'op': "assign_points_to_clusters",
        'delta': 10,
        'predicate': "1=1",
        'done': "false"
    }) + "\n"
    client_socket.sendall(response.encode('utf-8'))


def compute_next_centroids(client_socket):
    _ = json.loads(read_line(client_socket))
    response = json.dumps({
        'op': "compute_new_centroids",
        'delta': 10,
        'predicate': "1=1",
        'done': "false"
    }) + "\n"
    client_socket.sendall(response.encode('utf-8'))




if __name__ == '__main__':

    data = pd.read_csv("../data/iris.csv", sep=',')
    le = LabelEncoder()
    data["species"] = le.fit_transform(data["species"])

    X_scaled = StandardScaler().fit_transform(data)
    pca = PCA(n_components=5)
    X5 = pca.fit_transform(X_scaled)
    X5_unique = np.unique(X5, axis=0)

    k = 3
    D = 5
    kmeans = KMeans(n_clusters=k, random_state=42)
    labels = kmeans.fit_predict(X5_unique)
    centroids = kmeans.cluster_centers_

    cols = ["x1", "x2", "x3", "x4", "x5"]
    res_df = pd.DataFrame(X5_unique, columns=cols)
    res_df.insert(0, "cluster", labels + 1)  # Cluster 1..k statt 0..k-1

    # 5) Speichern als CSV (flat, gut lesbar)
    res_df.to_csv("clusters_iris_pca5.csv", index=False)

    # 6) Zusätzlich gruppiert als JSON: { "1": [[...],[...]], "2": ... }
    grouped = {int(c): res_df[res_df["cluster"] == c][cols].values.tolist()
               for c in sorted(res_df["cluster"].unique())}
    with open("clusters_iris_pca5.json", "w", encoding="utf-8") as f:
        json.dump(grouped, f, ensure_ascii=False, indent=2)



    centroidsB = X5_unique[np.random.choice(X5_unique.shape[0], k, replace=False)]


    N = len(X5_unique)
    b_format_points = points_set_b_format(X5_unique)
    point_mapping = point_map_b_format(X5_unique)
    centroid_map_b = centroid_map_b_format(centroidsB)
    color_map = simple_color_map(k)

    print(f"Anzahl Punkte: {N}")
    print(f"POINTS: {b_format_points[:200]}{' ...' if len(b_format_points)>200 else ''}")
    print(f"POINT_MAP (prefix): {point_mapping[:200]}{' ...' if len(point_mapping)>200 else ''}")
    print(f"CENTROID_MAP: {centroid_map_b}")

    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as client_socket:
            port = int(sys.argv[1])
            client_socket.connect(("127.0.0.1", port))

            initialize(client_socket, D, b_format_points, centroid_map_b, k, point_mapping, color_map)


            for _ in range(20):
                assign_points_to_clusters(client_socket)
                compute_next_centroids(client_socket)

    except Exception as e:
        print(f"Error: {e}")
