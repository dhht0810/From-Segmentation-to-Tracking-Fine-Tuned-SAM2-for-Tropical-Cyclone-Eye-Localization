import os
import torch
import numpy as np
import gc
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import warnings

def plot_pressure_wind_vorticity(lon, lat, pressure, u, v, zeta, title, zeta_min, zeta_max, output_folder):
    fig = plt.figure(figsize=(14, 7))
    ax = plt.axes(projection=ccrs.PlateCarree())

    cf = ax.contourf(lon, lat, zeta, levels=20, cmap='RdBu_r', vmin=zeta_min, vmax=zeta_max,
                     extend='both', transform=ccrs.PlateCarree())

    cs = ax.contour(lon, lat, pressure, levels=15, colors='black', linewidths=1, transform=ccrs.PlateCarree())
    ax.clabel(cs, inline=True, fontsize=8, fmt='%.0f')

    skip = (slice(None, None, 10), slice(None, None, 10))  # skip nhiều hơn để nhẹ hơn
    ax.quiver(lon[skip[1]], lat[skip[0]], u[skip], v[skip], scale=400, width=0.0025, transform=ccrs.PlateCarree())


    ax.coastlines()
    ax.add_feature(cfeature.BORDERS, linestyle=':')
    ax.add_feature(cfeature.LAND, facecolor='lightgray')
    ax.add_feature(cfeature.OCEAN, facecolor='lightblue')
    ax.gridlines(draw_labels=True)

    plt.colorbar(cf, orientation='vertical', label='Vorticity (s⁻¹)')
    plt.title(f'{title} - Pressure, Wind, Vorticity')
    plt.tight_layout()

    os.makedirs(output_folder, exist_ok=True)
    output_path = os.path.join(output_folder, f"{title}.jpg")  # PNG format
    plt.savefig(output_path, dpi=300)
    plt.close()


def process_single_file(args):
    file, folder_path, zeta_min, zeta_max, output_folder = args
    try:
        file_path = os.path.join(folder_path, file)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore",category=FutureWarning)
            data = torch.load(file_path, map_location='cpu')  # Load .pt file
        
        # Extract pressure, u, v (reversed along latitude)
        pressure = data[0].numpy()[::-1, :]
        u = data[1].numpy()[::-1, :]
        v = data[2].numpy()[::-1, :]

        # Generate lat/lon grid (adjust as needed)
        lat_min, lat_max = 0, 30
        lon_min, lon_max = 100, 150
        n_lat, n_lon = pressure.shape
        lat = np.linspace(lat_min, lat_max, n_lat)
        lon = np.linspace(lon_min, lon_max, n_lon)
        lat_grid, lon_grid = np.meshgrid(lat, lon, indexing="ij")

        # Compute vorticity
        lat_rad = np.deg2rad(lat)
        dy = 111000  # meters
        dx = 111000 * np.cos(lat_rad[:, None])
        Omega = 7.29e-5  # Earth's rotation

        dvdx = np.gradient(v, axis=1) / dx
        dudy = np.gradient(u, axis=0) / dy
        zeta = dvdx - dudy + 2 * Omega * np.sin(lat_rad[:, None])

        filename = os.path.splitext(file)[0]

        # Plotting
        plot_pressure_wind_vorticity(lon, lat, pressure, u, v, zeta, filename,
                                     zeta_min, zeta_max, output_folder)

        # Cleanup
        del pressure, u, v, zeta, lat, lon, lat_rad, dvdx, dudy
        gc.collect()

    except Exception as e:
        print(f"Error processing {file}: {e}")


def process_folder_sequential(folder_path, output_folder="output_images"):
    # Ensure output_folder exists
    os.makedirs(output_folder, exist_ok=True)

    # Get sorted list of .nc files
    files = sorted([f for f in os.listdir(folder_path) if f.endswith('.pt')],reverse=True)

    # Predefined global vorticity range
    zeta_min, zeta_max = -1.5e-5,1.05e-4
    print(f"Global vorticity range: {zeta_min:.2e} to {zeta_max:.2e}")

    # Get base names of all files in output folder (regardless of extension)
    processed_basenames = {
        os.path.splitext(f)[0] for f in os.listdir(output_folder)
    }

    for file in files:
        file_path = os.path.join(folder_path, file)
        base_name = os.path.splitext(file)[0]
        if base_name in processed_basenames:
            print(f"Skipping already processed file: {file}")
        else:
            process_single_file((file, folder_path, zeta_min, zeta_max, output_folder))

         # Delete the file after processing or skipping
        try:
            os.remove(file_path)
            print(f"Deleted file: {file}")
        except Exception as e:
            print(f"Error deleting file {file}: {e}")
        gc.collect()



folder_path = "data/Data_pt"
process_folder_sequential(folder_path, output_folder="finetune_data/images")