"""Figures of the group networks: heatmaps, circle plots and 3D brains."""

import contextlib
import ctypes
import itertools
import logging
import os
import sys
from typing import Sequence

import matplotlib as mpl
import matplotlib.cm as cm
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import open3d as o3d
import pandas as pd
from skimage import measure

from .circle_plot import plot_connectivity_circle
from .figure_config import BrainType
from .inputs import PetData

logger = logging.getLogger(__name__)

# Keep text editable in vector output (Illustrator, Inkscape) instead of converting it to outlines.
mpl.rcParams["svg.fonttype"] = "none"
mpl.rcParams["pdf.fonttype"] = 42

NODE_SIZE_CTE = 1


def get_vmin(networks: np.ndarray) -> float:
    """Smallest non-zero weight, the lower end of the color scale (0 when every network is empty)."""
    nonzero = networks[networks != 0]
    return float(nonzero.min()) if nonzero.size else 0.0


def _group_names(data: PetData) -> list:
    return [name for _, name in data]


def plot_networks_3d(
    data: PetData,
    networks: np.ndarray,
    regions: Sequence[str],
    atlas_path: str,
    coords: np.ndarray,
    brain_type: str,
    results_dir: str,
    interactive: bool = False,
    min_value: float = None,
    color_map: str = "turbo",
) -> None:
    """One PNG per group; ``coords`` is the (n_regions, 3) array in the order of ``regions``."""
    if min_value is None:
        min_value = get_vmin(networks)

    for g, group in enumerate(_group_names(data)):
        plot_3d(
            atlas=atlas_path,
            regions=regions,
            coords=coords,
            network=networks[:, :, g],
            brain_type=brain_type,
            output_path=os.path.join(results_dir, f"{group}_brain.png"),
            v_min=min_value,
            cmap=color_map,
            interactive=interactive,
        )
    if interactive:
        sys.exit(0)


def plot_networks_2d(
    data: PetData,
    networks: np.ndarray,
    regions: Sequence[str],
    results_dir: str,
    output_format: str = "png",  # png, pdf, svg
    interactive: bool = False,
    min_value: float = None,
    color_map: str = "turbo",
    facecolor: str = "white",
    textcolor: str = "black",
) -> None:
    output_format = output_format.lstrip(".").lower()
    if min_value is None:
        min_value = get_vmin(networks)

    for g, group in enumerate(_group_names(data)):
        network = networks[:, :, g] - np.eye(networks.shape[0])
        output_path = os.path.join(results_dir, f"{group}_circle_plot.{output_format}")
        fig, _ = plot_connectivity_circle(
            con=network,
            node_names=list(regions),
            colormap=color_map,
            vmin=min_value,
            vmax=1,
            colorbar=True,
            facecolor=facecolor,
            textcolor=textcolor,
            show=interactive,
        )
        fig.savefig(output_path, facecolor=facecolor)
        plt.close()


def plot_networks_heatmaps(
    data: PetData,
    networks: np.ndarray,
    regions: Sequence[str],
    results_dir: str,
    output_format: str = "png",  # png, pdf, svg
    color_map: str = "turbo",
    min_value: float = None,
) -> None:
    output_format = output_format.lstrip(".").lower()
    if min_value is None:
        min_value = get_vmin(networks)

    for g, group in enumerate(_group_names(data)):
        output_path = os.path.join(results_dir, f"{group}_heatmap.{output_format}")
        plot_heatmap(network=networks[:, :, g], regions=regions, output_path=output_path, v_min=min_value,
                     cmap=color_map)
        logger.debug(f"Heatmap image saved to {output_path}")


def plot_heatmap(
    network: np.ndarray,
    regions: Sequence[str],
    output_path: str,
    v_min: float = 0,
    cmap: str = "turbo",
) -> None:
    # Zero entries (non-significant edges) are left blank.
    data = np.ma.masked_equal(np.asarray(network, dtype=float), 0)

    n = len(regions)
    fig, ax = plt.subplots(1, 1, figsize=(12, max(10, 0.16 * n)))
    mesh = ax.pcolormesh(data, cmap=cmap, vmin=v_min, vmax=1, edgecolors="k", linewidth=0.05)
    fig.colorbar(mesh, ax=ax)

    # Row 0 at the top, ROI labels only on the y axis.
    ax.invert_yaxis()
    ax.set_yticks(np.arange(n) + 0.5, list(regions), rotation=0, fontsize=10 if n <= 40 else 6)
    ax.set_xticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    fig.savefig(output_path, bbox_inches="tight")
    plt.close()


def plot_3d(
    atlas: str,
    regions: Sequence[str],
    coords: np.ndarray,
    network: np.ndarray,
    brain_type: str,
    output_path: str = "brain.png",
    v_min: float = 0,
    cmap: str = "turbo",
    interactive: bool = False,
) -> None:
    """3D brain: the atlas surface, one sphere per region (sized by degree) and one tube per edge."""
    atlas = nib.load(atlas)
    labels = list(regions)
    # Copy: the coordinates are shifted into the atlas space below.
    coordinates = {r: np.array(c, dtype=float) for r, c in zip(labels, np.asarray(coords, dtype=float))}
    network = pd.DataFrame(network, columns=labels, index=labels)

    norm = mpl.colors.Normalize(vmin=v_min, vmax=1)
    m = cm.ScalarMappable(norm=norm, cmap=cmap)

    # Obtain the non repeated pairs between rois
    pairs = np.array(list(itertools.combinations(labels, 2)))

    # Get Voxel Size:
    x_step = atlas.affine[0, 2]
    y_step = atlas.affine[1, 1]
    z_step = atlas.affine[2, 0]

    # Get Origin of image space
    x_start = atlas.affine[0, 3]
    y_start = atlas.affine[1, 3]
    z_start = atlas.affine[2, 3]

    # Get number os slices in the x plane
    x_dim = atlas.shape[2]

    # Get numpy array data and interchange axes to the X, Y, Z order
    brain = atlas.get_fdata()
    brain = np.swapaxes(brain, 0, 2)

    # discretize volume surface
    verts, faces, _, _ = measure.marching_cubes(
        brain, 10, spacing=(abs(x_step), abs(y_step), abs(z_step)), method="lorensen"
    )

    # Converts verts to three axis
    x, y, z = zip(*verts)

    # Adjusts coordinates to our atlas
    for k in coordinates.keys():
        coordinates[k][0] = coordinates[k][0] - (abs(x_start) + (abs(x_step) * -1) * x_dim)
        coordinates[k][1] = coordinates[k][1] - y_start
        coordinates[k][2] = coordinates[k][2] - z_start

    # Gets x, y and z coordinates of all rois
    Xn = [coordinates[k][0] for k in coordinates.keys()]  # x-coordinates of nodes
    Yn = [coordinates[k][1] for k in coordinates.keys()]  # y-coordinates
    Zn = [coordinates[k][2] for k in coordinates.keys()]  # z-coordinates

    # Size of nodes are associated with the node degree
    sizes = []
    strength = {}
    degree = {}
    for i, voi in enumerate(labels):
        sizes.append(np.sum(network.iloc[i] != 0) * 1.0)
        strength[voi] = np.sum(network.iloc[i])
        degree[voi] = np.sum(network.iloc[i] != 0) - 1

    adjSizes = []
    # Adjust sizes
    for i in range(len(labels)):
        adjSizes.append(sizes[i] ** 1.7 + NODE_SIZE_CTE)

    if brain_type == BrainType.MICE_RAT:
        NODE_MAX_SIZE = 0.65
    if brain_type == BrainType.HUMAN:
        NODE_MAX_SIZE = 8

    adjSizes = adjSizes / np.max(adjSizes) * NODE_MAX_SIZE

    ##### Open3D scene ###
    if brain_type == BrainType.MICE_RAT:
        view = (-55, 54, 71)  # mayavi-style (azimuth, elevation, distance) that looks well for rodent brains
        rtube = 0.03
        node_color = (1.0, 1.0, 1.0)
    elif brain_type == BrainType.HUMAN:
        view = (180, 90, 546)
        rtube = 0.08
        node_color = (0.0, 0.0, 0.58)
    else:
        raise ValueError("Non supported brain_type. Supported types are 'mice/rat' and 'human'.")

    # Brain surface mesh
    brain_mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(np.asarray(verts, dtype=float)),
        o3d.utility.Vector3iVector(np.asarray(faces, dtype=np.int32)),
    )
    brain_mesh.compute_vertex_normals()
    brain_mesh.paint_uniform_color((0.82, 0.82, 0.82))

    # Edges as tubes, colored by correlation strength
    edges_mesh = o3d.geometry.TriangleMesh()
    for p in pairs:
        correlation = network[p[0]][p[1]]
        if correlation != 0:
            color_rgb = m.to_rgba(correlation)[0:3]
            edges_mesh += _make_tube(coordinates[p[0]], coordinates[p[1]], rtube, color_rgb)

    # Nodes as spheres, sized by degree
    nodes_mesh = o3d.geometry.TriangleMesh()
    for i in range(len(labels)):
        sphere = o3d.geometry.TriangleMesh.create_sphere(radius=adjSizes[i] / 2, resolution=20)
        sphere.translate((Xn[i], Yn[i], Zn[i]))
        sphere.paint_uniform_color(node_color)
        nodes_mesh += sphere
    edges_mesh.compute_vertex_normals()
    nodes_mesh.compute_vertex_normals()

    # Camera: look at the brain center from the requested direction, at a distance that fits the brain
    bbox = brain_mesh.get_axis_aligned_bounding_box()
    center = bbox.get_center()
    radius = np.linalg.norm(bbox.get_extent()) / 2
    distance = 1.1 * radius / np.sin(np.radians(CAMERA_FOV_DEG / 2))
    eye = _view_to_eye(view[0], view[1], distance, focal=center)

    if interactive:
        o3d.visualization.draw_geometries(
            [brain_mesh, edges_mesh, nodes_mesh], window_name=os.path.basename(output_path), width=1000, height=1000
        )
    else:
        with _silence_native_output():
            _render_offscreen(brain_mesh, edges_mesh, nodes_mesh, center, eye, output_path)
        logger.debug(f"3D brain image saved to {output_path}")


CAMERA_FOV_DEG = 30.0


def _view_to_eye(azimuth: float, elevation: float, distance: float, focal: np.ndarray) -> np.ndarray:
    """Convert a mayavi-style view (azimuth about z, elevation from z, distance) into a camera position."""
    az, el = np.radians(azimuth), np.radians(elevation)
    direction = np.array([np.cos(az) * np.sin(el), np.sin(az) * np.sin(el), np.cos(el)])
    return np.asarray(focal) + distance * direction


def _make_tube(p0, p1, radius: float, color) -> o3d.geometry.TriangleMesh:
    """Cylinder from p0 to p1 with the given radius and RGB color."""
    p0, p1 = np.asarray(p0, dtype=float), np.asarray(p1, dtype=float)
    direction = p1 - p0
    length = np.linalg.norm(direction)
    tube = o3d.geometry.TriangleMesh.create_cylinder(radius=radius, height=length, resolution=12, split=1)
    if length > 0:
        z = np.array([0.0, 0.0, 1.0])
        d = direction / length
        axis = np.cross(z, d)
        s = np.linalg.norm(axis)
        angle = np.arctan2(s, np.dot(z, d))
        if s > 1e-8:
            tube.rotate(o3d.geometry.get_rotation_matrix_from_axis_angle(axis / s * angle), center=(0, 0, 0))
        elif angle > np.pi / 2:  # anti-parallel
            tube.rotate(o3d.geometry.get_rotation_matrix_from_axis_angle([np.pi, 0, 0]), center=(0, 0, 0))
    tube.translate((p0 + p1) / 2)
    tube.paint_uniform_color(color)
    return tube


def _flush_c_stdio() -> None:
    try:
        ctypes.CDLL(None).fflush(None)
    except (OSError, AttributeError):  # no C runtime symbols available (e.g. Windows)
        pass


@contextlib.contextmanager
def _silence_native_output():
    """Discard what native code (Open3D's Filament renderer) writes directly to stdout/stderr."""
    sys.stdout.flush()
    sys.stderr.flush()
    saved = [os.dup(1), os.dup(2)]
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, 1)
        os.dup2(devnull, 2)
        yield
    finally:
        _flush_c_stdio()  # native output is buffered; flush it while it still goes to /dev/null
        os.dup2(saved[0], 1)
        os.dup2(saved[1], 2)
        for fd in (*saved, devnull):
            os.close(fd)


def _render_offscreen(
    brain_mesh, edges_mesh, nodes_mesh, center, eye, output_path: str, size: int = 2000, lit: bool = True
) -> None:
    """Render the scene headlessly (EGL) and save it as an image."""
    from open3d.visualization import rendering

    renderer = rendering.OffscreenRenderer(size, size)
    scene = renderer.scene
    scene.set_background([1.0, 1.0, 1.0, 1.0])
    scene.view.set_post_processing(False)
    scene.scene.set_sun_light([0.3, 0.2, -1.0], [1.0, 1.0, 1.0], 120000)
    scene.scene.enable_sun_light(True)
    scene.scene.set_indirect_light_intensity(60000)

    brain_mat = rendering.MaterialRecord()
    brain_mat.shader = "defaultLitTransparency"
    brain_mat.base_color = [0.82, 0.82, 0.82, 0.12]

    solid_mat = rendering.MaterialRecord()
    solid_mat.shader = "defaultLit" if lit else "defaultUnlit"

    if len(edges_mesh.vertices) > 0:
        scene.add_geometry("edges", edges_mesh, solid_mat)
    scene.add_geometry("nodes", nodes_mesh, solid_mat)
    scene.add_geometry("brain", brain_mesh, brain_mat)

    renderer.setup_camera(CAMERA_FOV_DEG, np.asarray(center), np.asarray(eye), [0.0, 0.0, 1.0])
    image = renderer.render_to_image()
    o3d.io.write_image(output_path, image)
