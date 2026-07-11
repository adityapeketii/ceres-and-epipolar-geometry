import open3d as o3d

# Load the main map
map_pcd = o3d.io.read_point_cloud("/home/aditya-peketi/Documents/GitHub/MR/MR-Project/test_data/target/target.pcd")
map_pcd.paint_uniform_color([0, 0, 1])  # Blue

# Load a localized scan
scan_pcd = o3d.io.read_point_cloud("/home/aditya-peketi/Documents/GitHub/MR/MR-Project/test_data/output/2025_11_11_19_54_48/32.pcd")
scan_pcd.paint_uniform_color([1, 0, 0])  # Red

o3d.visualization.draw_geometries([map_pcd, scan_pcd])
