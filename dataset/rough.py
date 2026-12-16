import trimesh
import numpy as np

def sample_points(recepticle_path):
    mesh = trimesh.load_mesh(recepticle_path)
    min_values = np.min(mesh.vertices,axis=0)
    max_values = np.max(mesh.vertices,axis=0)
    vertices = [[min_values[0], min_values[1], min_values[2]],[min_values[0], min_values[1], max_values[2]],[min_values[0], max_values[1], min_values[2]],[min_values[0], max_values[1], max_values[2]],[max_values[0], min_values[1], min_values[2]],[max_values[0], min_values[1], max_values[2]],[max_values[0], max_values[1], min_values[2]],[max_values[0], max_values[1], max_values[2]]]
    faces = [[0,1,2],[1,2,3],[0,6,2],[0,4,6],[7,5,4],[7,4,6],[1,3,5],[5,7,3],[0,1,4],[1,4,5],[2,3,6],[3,6,7]]
    bbox = trimesh.Trimesh(vertices,faces)
    points = trimesh.sample.sample_surface(bbox,1000)[0]
    noisy_points = points + np.random.normal(0, 0.1, points.shape)
    min_x, min_y, min_z = min_values
    max_x, max_y, max_z = max_values
    mask = (noisy_points[:, 0] < min_x) | (noisy_points[:, 0] > max_x) |(noisy_points[:, 1] < min_y) | (noisy_points[:, 1] > max_y)
    filtered_points = noisy_points[mask]
    mask = (filtered_points[:, 2] < max_z) & (filtered_points[:, 2] > (min_z+0.1)) 
    filtered_points = filtered_points[mask]
    trimesh.Trimesh(filtered_points).export("filter.obj")