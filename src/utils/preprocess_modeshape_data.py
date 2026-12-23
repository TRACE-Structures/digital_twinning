'''Preprocessing functions for mode shape data handling in digital twinning.'''

from __future__ import annotations

import pyuff
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from uncertain_variables import Variable, UniformDistribution, VariableSet
import seaborn as sns
import re
from collections.abc import Iterable
from dataclasses import dataclass, field

def compute_dot_products(input_eigenvectors : np.ndarray, reference_eigenvectors: np.ndarray) -> np.ndarray:
    '''
        Calculates dot products between eigenvectors and reference eigenvectors.
        
        Parameters
        ----------
        input_eigenvectors : ndarray of shape (n_samples, n_nodes)
            Array of eigenvectors.
            
        reference_eigenvectors : ndarray of shape (n_clusters, n_nodes)
            Array of reference_eigenvectors.
            
        Returns
        -------
        dot_product : ndarray of shape (n_samples, 1, n_clusters)
            Matrix of dot products between input eigenvectors and typical eigenvectors.
    '''
    
    num_of_samples = input_eigenvectors.shape[0]
    num_of_modes = input_eigenvectors.shape[1]
    num_of_components = input_eigenvectors.shape[2]
    input_eigenvectors_reshaped = input_eigenvectors.reshape(-1, num_of_components)
    dot_products = np.dot(input_eigenvectors_reshaped, reference_eigenvectors.T)
    dot_products = dot_products.reshape(num_of_samples, num_of_modes, -1)
    return dot_products

def flip_eigenvectors(input_eigenvectors: np.ndarray, reference_eigenvectors: np.ndarray | None = None) -> np.ndarray:
    '''
        Flips eigenvectors by clusters to the direction of the typical eigenvectors.
        
        Parameters
        ----------
        input_eigenvectors : ndarray of shape (n_samples, n_nodes)
            Array of eigenvectors.
            
        reference_eigenvectors : ndarray of shape (n_clusters, n_nodes), default=None
            Array of reference_eigenvectors.
        
        Returns
        -------
        flipped_eigenvectors : ndarray
            Flipped versions of the input eigenvectors.
    '''
    
    input_eigenvectors = np.expand_dims(input_eigenvectors, axis=1)
    reference_eigenvectors = input_eigenvectors[0].copy() if reference_eigenvectors is None else reference_eigenvectors
    dot_products = compute_dot_products(input_eigenvectors, reference_eigenvectors)
    max_abs_indices = np.argmax(np.abs(dot_products), axis=-1)
    max_abs_signs = np.sign(dot_products[np.arange(dot_products.shape[0])[:, None], np.arange(dot_products.shape[1]), max_abs_indices])
    flipped_eigenvectors = input_eigenvectors*max_abs_signs[:,:,np.newaxis]
    flipped_eigenvectors = flipped_eigenvectors.reshape(flipped_eigenvectors.shape[0], flipped_eigenvectors.shape[2])
    return flipped_eigenvectors

sensor_cols = ['phi_sensor_1_real', 'phi_sensor_1_imag', 'phi_sensor_2_real',
       'phi_sensor_2_imag', 'phi_sensor_3_real', 'phi_sensor_3_imag',
       'phi_sensor_4_real', 'phi_sensor_4_imag', 'phi_sensor_5_real',
       'phi_sensor_5_imag', 'phi_sensor_6_real', 'phi_sensor_6_imag']
modeshape_cols = ['frequency'] + sensor_cols

def df_from_unv(unv_filename):
    """
        Reads a UNV file and returns a Pandas DataFrame with the data.
    """
    extracted_data = []
    try:
        read_uff = pyuff.UFF(unv_filename)
        all_datasets = read_uff.read_sets()

        for dataset in all_datasets:
            if isinstance(dataset, dict) and dataset.get('type') == 55:
                node_nums = dataset.get('node_nums')
                r1_data = dataset.get('r1')
                r2_data = dataset.get('r2')
                frequency = dataset.get('freq', 0.0)
                xi = dataset.get('modal_damp_vis', 0.0)
                mode_id = dataset.get('mode_n', 0)
                time = dataset.get('id1', None)

                if node_nums is not None and r1_data is not None:
                    row_data = {
                        'Datetime': time,
                        'mode_id': mode_id,
                        'frequency': frequency,
                        'xi': xi,
                    }
                    for i, node_num in enumerate(node_nums):
                        row_data[f'phi_sensor_{node_num}_real'] = r1_data[i]
                        row_data[f'phi_sensor_{node_num}_imag'] = r2_data[i]

                    extracted_data.append(row_data)

        if extracted_data:
            df = pd.DataFrame(extracted_data)
            df['Datetime'] = pd.to_datetime(df['Datetime'], utc=True)
            return df
        else:
            print("\nNo valid Dataset 55 data arrays (node_nums/r1) found.")
            return pd.DataFrame()

    except Exception as e:
        print(f"An error occurred: {e}")
        return pd.DataFrame()

def preprocess_weather_data(weather_file, time_column='date'):
    '''
    Preprocess weather data from a CSV file.

    Parameters
    ----------
    weather_file : str
        Path to the weather CSV file.
    time_column : str, optional
        Column containing the weather timestamp.

    Returns
    -------
    weather_df : pd.DataFrame
        Preprocessed weather DataFrame.
    '''

    weather_df = pd.read_csv(weather_file, index_col=None)
    if time_column in weather_df.columns:
        weather_df['Datetime'] = pd.to_datetime(weather_df[time_column], utc=True)
        weather_df = weather_df.drop(columns=[time_column])
    weather_df = weather_df.dropna()
    return weather_df

def preprocess_weather_df(df, time_column='date'):
    '''
    Preprocess weather data stored in a DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Weather DataFrame.
    time_column : str, optional
        Column containing the weather timestamp.

    Returns
    -------
    weather_df : pd.DataFrame
        Preprocessed weather DataFrame.
    '''
    weather_df = df.copy()
    if time_column == weather_df.index.name:
        weather_df = weather_df.reset_index()
    if time_column in weather_df.columns:
        weather_df['Datetime'] = pd.to_datetime(weather_df[time_column], utc=True)
        weather_df = weather_df.drop(columns=[time_column])
    weather_df = weather_df.dropna()
    return weather_df

def merge_dataframes(df_modeshapes, df_weather, time_column='Datetime'):
    '''
    Merge mode-shape and weather DataFrames on timestamps.

    Parameters
    ----------
    df_modeshapes : pd.DataFrame
        DataFrame containing mode-shape data.
    df_weather : pd.DataFrame
        DataFrame containing weather data.
    time_column : str, optional
        Timestamp column used for the merge.

    Returns
    -------
    merged_df : pd.DataFrame
        Merged DataFrame.
    '''
    if time_column in df_modeshapes.columns and time_column in df_weather.columns:
        df_a = df_modeshapes.sort_values(by=time_column)
        df_b = df_weather.sort_values(by=time_column)
        merged_df = pd.merge_asof(df_a, df_b, on=time_column, direction='nearest') # merge based on the nearest time
    else:
        merged_df = df_modeshapes.join(df_weather, how="inner")
    if 'mode id' in merged_df.columns: # is this still needed?
        merged_df = merged_df.rename(columns={'mode id': 'mode_id'})

    return merged_df

def separate__and_flip_modes(merged_df):
    '''
    Separate merged mode-shape data and flip eigenvector signs.

    Parameters
    ----------
    merged_df : pd.DataFrame
        DataFrame containing the merged data.

    Returns
    -------
    modeshapes_dict : dict
        Dictionary keyed by mode identifier with DataFrames as values.
    '''

    modeshapes_df = merged_df.copy()
    modes = set(modeshapes_df['mode_id'])
    modeshapes_dict = {}
    for mode in modes:
        modeshapes_dict[mode] = modeshapes_df[modeshapes_df['mode_id'] == mode].drop(['mode_id'], axis=1).sort_values(by='Datetime')

        new_df = modeshapes_dict[mode]
        cols = new_df.columns
        df = new_df[sensor_cols].copy()
        new_df1 = pd.DataFrame(flip_eigenvectors(df.values, reference_eigenvectors=None), columns=sensor_cols)
        for col in cols:
            if col not in sensor_cols:
                new_df1[col] = new_df[col].values
        modeshapes_dict[mode] = new_df1.copy()

    return modeshapes_dict

def merge_modes(modeshapes_dict):
    '''
        Merges the modes from the modeshapes dictionary back into a single DataFrame.

        Parameters
        -----------
            modeshapes_dict: dictionary
                Dictionary with mode ids as keys and DataFrames as values

        Returns
        -------
            modeshapes_df: pd.DataFrame
                mMrged DataFrame containing all modes
    '''

    for i in modeshapes_dict.keys():
        df = modeshapes_dict[i]
        df['mode_id'] = pd.Series([i] * df.shape[0])
        modeshapes_dict[i] = df

    modeshapes_df = pd.concat([modeshapes_dict[i] for i in modeshapes_dict.keys()])

    return modeshapes_df

def select_modes(df, modes, X_cols):
    '''
    Select modes and pivot them into separate feature columns.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing the merged data.
    modes : list
        Mode identifiers to select.
    X_cols : list
        Weather columns to retain.

    Returns
    -------
    final_df : pd.DataFrame
        DataFrame with selected modes and pivoted columns.
    '''

    # Pivot the DataFrame
    if 'Datetime' not in X_cols:
        X_cols = ['Datetime'] + X_cols

    modeshape_cols2 = [col for col in modeshape_cols if col in df.columns]
    pivoted_df = df.pivot_table(index=X_cols,
                                columns='mode_id',
                                values=modeshape_cols2,
                                aggfunc='first') # 'first' works assuming no duplicates for (time, mode_id)

    # Flatten the MultiIndex columns
    pivoted_df.columns = [f'{col[0]}_mode_{col[1]}' for col in pivoted_df.columns]
    final_df = pivoted_df.reset_index()

    ordered_columns = X_cols
    for mode in modes:
        for col_name in modeshape_cols2:
            ordered_columns.append(f'{col_name}_mode_{mode}')

    final_df = final_df[ordered_columns]

    return final_df

def select_cols(data, modes, X_cols, y_cols):
    '''
    Select input features and output targets for the specified modes.

    Parameters
    ----------
    data : pd.DataFrame
        DataFrame containing the merged data.
    modes : list
        Mode identifiers to select.
    X_cols : list
        Weather columns to use as input features.
    y_cols : {'frequency', 'modeshapes', 'frequency+modeshapes'} or list of str
        Target columns or target type to select.

    Returns
    -------
    X : pd.DataFrame
        DataFrame of input features.
    y : pd.DataFrame
        DataFrame of output targets.
    Q : VariableSet
        Variable set containing the input variables.
    y_names : list of str
        Names of the selected output targets.
    '''

    modes = sorted(modes)
    df = select_modes(data, modes, X_cols)

    selected_cols = []

    if y_cols == 'frequency':
        for col in df.columns:
            if 'frequency' in col:
                selected_cols.append(col)
    elif y_cols == 'modeshapes':
        for mode in modes:
            selected_cols.extend([f"{prefix}_mode_{mode}" for prefix in sensor_cols])
    elif y_cols == 'frequency+modeshapes':
        for mode in modes:
            selected_cols.extend([f"{prefix}_mode_{mode}" for prefix in modeshape_cols])

    X = df[X_cols]
    selected = [col for col in selected_cols if col in df.columns]
    y = df[selected]

    # preserve timestamps
    timestamps = df["Datetime"]
    X.index = timestamps
    y.index = timestamps

    Q = VariableSet()
    for col in X_cols:
        Q.add(Variable(col, UniformDistribution(df[col].min(), df[col].max())))
    y_names = selected

    return X, y, Q, y_names

def plot_correlation(input_df: pd.DataFrame,
                     output_df: pd.DataFrame,
                     input_features: list = None,
                     output_features: list = None,
                     annot: bool = True,
                     mode: str = 'input-output') -> plt.Figure:
    '''
    Plot correlations between input and output features.

    Parameters
    ----------
    input_df : pd.DataFrame
        Input features DataFrame.
    output_df : pd.DataFrame
        Output targets DataFrame.
    input_features : list of str, optional
        Input feature names to include.
    output_features : list of str, optional
        Output feature names to include.
    annot : bool, optional
        Whether to annotate the heatmap with correlation values.
    mode : {'input-output', 'input-input', 'output-output'}, optional
        Pair of feature groups to correlate.

    Returns
    -------
    matplotlib.figure.Figure
        Correlation heatmap figure.
    '''

    base_cell_size = 0.8
    max_figsize = (20, 15)

    # Keep only numeric columns
    input_df = input_df.select_dtypes(include='number')
    output_df = output_df.select_dtypes(include='number')

    # Filter selected features
    if input_features:
        input_df = input_df[input_features]
    if output_features:
        output_df = output_df[output_features]

    # Determine correlation matrix based on mode
    if mode == 'input-output':
        correlations = pd.DataFrame(index=input_df.columns, columns=output_df.columns)
        for input_col in input_df.columns:
            for output_col in output_df.columns:
                correlations.loc[input_col, output_col] = input_df[input_col].corr(output_df[output_col])
    elif mode == 'input-input':
        correlations = input_df.corr()
    elif mode == 'output-output':
        correlations = output_df.corr()
    else:
        raise ValueError("Invalid mode. Choose from 'input-output', 'input-input', or 'output-output'.")

    correlations = correlations.astype(float)

    # Determine dynamic figure size: room for the cells plus room for the
    # tick labels, title and colorbar, so long feature names don't squash the heatmap
    label_len = max(len(str(c)) for c in list(correlations.index) + list(correlations.columns))
    label_space = min(3.5, 0.6 + 0.075 * label_len)          # inches taken by the longest label
    cells_h = max(2.5, base_cell_size * correlations.shape[0])
    cells_w = max(2.5, base_cell_size * correlations.shape[1])
    height = min(max_figsize[1], cells_h + 0.7 * label_space + 0.8)
    width = min(max_figsize[0], cells_w + label_space + 1.4)
    fig, ax = plt.subplots(figsize=(width, height), layout='constrained')

    # annotation size follows the cell size, so numbers stay inside their cells
    cell_in = min((width - label_space - 1.4) / correlations.shape[1],
                  (height - 0.7 * label_space - 0.8) / correlations.shape[0])
    annot_size = max(5, min(10, cell_in * 72 / 3.4))

    # Plot heatmap
    sns.heatmap(correlations, cmap='coolwarm', annot=annot, fmt=".2f",
                cbar=True, ax=ax, vmin=-1, vmax=1,
                annot_kws={'size': annot_size}, linewidths=0.5, linecolor='white',
                cbar_kws={'shrink': 0.8})
    ax.tick_params(axis='x', labelrotation=45, length=0)
    ax.tick_params(axis='y', labelrotation=0, length=0)
    plt.setp(ax.get_xticklabels(), ha='right', rotation_mode='anchor')

    # Set axis labels
    if mode == 'input-output':
        ax.set_xlabel('Output Features')
        ax.set_ylabel('Input Features')
        ax.set_title('Correlation Between Input and Output Features')
    elif mode == 'input-input':
        ax.set_title('Correlation Between Input Features')
    elif mode == 'output-output':
        ax.set_title('Correlation Between Output Features')

    return fig

def scatter_plot(input_df: pd.DataFrame,
                 output_df: pd.DataFrame,
                 x_col: str,
                 y_col: str,
                 hue_col: str = None,
                 title: str = None) -> plt.Figure:
    '''
    Create a scatter plot for two input or output features.

    Parameters
    ----------
    input_df : pd.DataFrame
        DataFrame containing input features.
    output_df : pd.DataFrame
        DataFrame containing output features.
    x_col : str
        Name of the feature used for the x-axis.
    y_col : str
        Name of the feature used for the y-axis.
    hue_col : str, optional
        Name of the feature used for color.
    title : str, optional
        Title for the plot.

    Returns
    -------
    matplotlib.figure.Figure
        Scatter plot figure.
    '''

    # Merge input and output DataFrames for flexibility
    if 'Datetime' in input_df.columns and 'Datetime' in output_df.columns:
        df = merge_dataframes(input_df, output_df)
        df = separate__and_flip_modes(df)
        df = merge_modes(df)
        df = df.sort_values(by='Datetime')

    else:
        df = pd.concat([input_df, output_df], axis=1)

    # Check if requested columns exist
    for col in [x_col, y_col, hue_col]:
        if col and col not in df.columns:
            raise ValueError(f"Column '{col}' not found in input or output DataFrames.")

    # Create plot
    fig, ax = plt.subplots(figsize=(10, 6), layout='constrained')
    sns.scatterplot(data=df, x=x_col, y=y_col, hue=hue_col, ax=ax)
    # hue legend outside the axes on the right, so it never covers points
    if ax.get_legend() is not None:
        sns.move_legend(ax, 'upper left', bbox_to_anchor=(1.01, 1), frameon=False)

    if not title:
        title = f'Scatter Plot of {x_col} vs {y_col}'

    ax.set_title(title)
    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)
    ax.grid(True, alpha=0.4)
    ax.set_axisbelow(True)      # grid behind the points

    return fig

def remove_constant_columns(df: pd.DataFrame) -> (pd.DataFrame):
    '''
    Remove columns whose values are constant.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.

    Returns
    -------
    df : pd.DataFrame
        DataFrame with constant columns removed.
    '''

    constant_cols = [col for col in df.columns if df[col].dropna().nunique() == 1]
    if constant_cols:
        print(f"Constant columns {constant_cols} were found and excluded.")
        df = df.drop(columns=constant_cols)
    return df

def effects_to_json(effects):
    """
    Convert a DataFrame of parameter effects into JSON-like OMA records.

    Parameters
    ----------
    effects : pd.DataFrame
        DataFrame containing mode frequencies and sensor eigenvectors.

    Returns
    -------
    output : list of dict
        JSON-like dictionaries containing the OMA data.
    """

    modes = sorted(
        {
            int(col.split("_mode_")[-1])
            for col in effects.columns
            if "_mode_" in col
        }
    )

    sensors = sorted(
        {
            col.split("_")[2]
            for col in effects.columns
            if col.startswith("phi_sensor_")
        },
        key=int
    )

    output = []

    for timestamp, row in effects.iterrows():

        oma = {
            "timestamp_start": str(timestamp),
            "timestamp_end": str(timestamp),
            "OMA_id": None,
            "flag": 0,
            "sensors": sensors,
            "modes": []
        }

        for mode_id in modes:

            mode = {
                "mode_id": mode_id,
                "frequency": row[f"frequency_mode_{mode_id}"],
                "phi": []
            }

            for sensor in sensors:

                mode["phi"].append({
                    "real": row[f"phi_sensor_{sensor}_real_mode_{mode_id}"],
                    "imag": row[f"phi_sensor_{sensor}_imag_mode_{mode_id}"]
                })

            oma["modes"].append(mode)

        output.append(oma)

    return output

def json2unv(json, file_name, sensor_coords=None, 
                    units_code=1, units_description='mm/newton', temp_mode=1, length=1.0, force=1.0, temp=1.0, temp_offset=1.0,
                    def_cs=0, disp_cs=0, color=0,
                    id1='NONE', id2='NONE', id3='NONE', id4='NONE', id5='NONE', model_type=1, analysis_type=2, data_ch=2, 
                    spec_data_type=8, data_type=2, n_data_per_node=3, load_case=1, modal_m=0, modal_damp_vis=0., modal_damp_his=0.):
    """
    Write JSON OMA data to a Universal File (UNV) file.

    Parameters
    ----------
    json : list of dict
        OMA records to write.
    file_name : str
        Name of the output UNV file.
    sensor_coords : dict, optional
        Mapping from sensor identifiers to coordinates.
    units_code : int, optional
        UNV units code.
    units_description : str, optional
        Description of the measurement units.
    temp_mode : int, optional
        UNV temperature mode.
    length : float, optional
        Length value for the UNV dataset.
    force : float, optional
        Force value for the UNV dataset.
    temp : float, optional
        Temperature value for the UNV dataset.
    temp_offset : float, optional
        Temperature offset for the UNV dataset.
    def_cs : int, optional
        Default coordinate-system identifier.
    disp_cs : int, optional
        Displacement coordinate-system identifier.
    color : int, optional
        UNV color identifier.
    id1, id2, id3, id4, id5 : str, optional
        Dataset identifiers.
    model_type : int, optional
        UNV model type.
    analysis_type : int, optional
        UNV analysis type.
    data_ch : int, optional
        UNV data channel.
    spec_data_type : int, optional
        UNV specific data type.
    data_type : int, optional
        UNV data type.
    n_data_per_node : int, optional
        Number of data values per node.
    load_case : int, optional
        UNV load-case identifier.
    modal_m : float, optional
        Modal mass value.
    modal_damp_vis : float, optional
        Modal viscous damping value.
    modal_damp_his : float, optional
        Modal hysteretic damping value.

    Returns
    -------
    None

    """

    unv_data = []
    imags = []

    if sensor_coords is None:
        sensor_coords = {
            '1': (0.0, 0.0, 0.0),
            '2': (0.0, 0.0, 0.0),
            '3': (0.0, 0.0, 0.0),
            '4': (0.0, 0.0, 0.0),
            '5': (0.0, 0.0, 0.0),
            '6': (0.0, 0.0, 0.0),
        }

    ## Prepare type 164 data
    units_data = pyuff.prepare_164(
        units_code=units_code,
        units_description=units_description,
        temp_mode=temp_mode,
        length=length,
        force=force,
        temp=temp,
        temp_offset=temp_offset
    )
    unv_data.append(units_data)

    ## Prepare type 15 data
    node_nums = []
    x, y, z = [], [], []

    for sensor_id in sorted(sensor_coords.keys(), key=int):
        node_nums.append(int(sensor_id))
        xi, yi, zi = sensor_coords[sensor_id]
        x.append(xi)
        y.append(yi)
        z.append(zi)

    if def_cs==0:
        def_cs=[0]*len(node_nums)
    if disp_cs==0:
        disp_cs=[0]*len(node_nums)
    if color==0:
        color=[0]*len(node_nums)
    node_data = pyuff.prepare_15(
        node_nums=node_nums,
        def_cs=def_cs,
        disp_cs=disp_cs,
        color=color,
        x=x,
        y=y,
        z=z
    )
    unv_data.append(node_data)

    ## Prepare type 55 data
    for oma in json:
        sensors = oma['sensors']
        node_nums = np.array([int(s) for s in sensors])
        timestamp = str(oma['timestamp_start'])

        modes = oma['modes']
        for idx, mode in enumerate(modes):
            freq = mode['frequency']
            mode_id = mode.get('mode_id', None)
            if mode_id < 0: # unv does not support negative mode IDs, skip if invalid
                continue
            phi = mode['phi']

            # Take the real and imaginary parts separately
            r1 = np.array([p['real'] for p in phi])
            r2 = np.array([p['imag'] for p in phi])
            imags.append(r2)
            r3 = np.zeros(len(r1))  # third component set to zero

            mode_data = pyuff.prepare_55(
                id1=timestamp,
                id2=id2,
                id3=id3,
                id4=id4,
                id5=id5,
                model_type=model_type,
                analysis_type=analysis_type,
                data_ch=data_ch,
                spec_data_type=spec_data_type,
                data_type=data_type,
                n_data_per_node=n_data_per_node,
                load_case=load_case,
                mode_n=mode_id,
                freq=freq,
                modal_m=modal_m,
                modal_damp_vis=modal_damp_vis,
                modal_damp_his=modal_damp_his,
                node_nums=node_nums,
                r1=r1,
                r2=r2,
                r3=r3
            )
            unv_data.append(mode_data)

    # UNV file saving
    uff = pyuff.UFF(file_name)
    uff.write_sets(unv_data)
    print(np.mean(imags), np.std(imags), imags)


"""Helpers for QoI DataFrames with columns f.<mode> and S.<mode>.<node>.<x|y|z>
(the format read_simulation_file returns and y_df.csv uses)."""


_FREQ_COL = re.compile(r"^f\.(\d+)$")
_SHAPE_COL = re.compile(r"^S\.(\d+)\.(\d+)\.([xyz])$")


def _parse_columns(columns):
    """Return {column: ("f", mode, None, None) | ("S", mode, node, axis)}."""
    parsed, unknown = {}, []
    for col in columns:
        if m := _FREQ_COL.match(str(col)):
            parsed[col] = ("f", int(m.group(1)), None, None)
        elif m := _SHAPE_COL.match(str(col)):
            parsed[col] = ("S", int(m.group(1)), int(m.group(2)), m.group(3))
        else:
            unknown.append(col)
    if unknown:
        raise ValueError(
            "Columns not of the form f.<mode> or S.<mode>.<node>.<x|y|z>: "
            f"{unknown[:5]}{' ...' if len(unknown) > 5 else ''}"
        )
    return parsed


def _normalize_directions(directions) -> set[str]:
    """Normalize direction names to x, y, and z identifiers.

    Parameters
    ----------
    directions : str or iterable of str
        Direction names or a sequence of direction names.

    Returns
    -------
    set of str
        Normalized direction identifiers.

    Raises
    ------
    ValueError
        If a direction is not x, y, z, ux, uy, or uz.
    """
    if isinstance(directions, str):
        directions = [directions] if directions.lower() in ("x", "y", "z", "ux", "uy", "uz") \
            else list(directions)
    out = set()
    for d in directions:
        a = str(d).lower()
        a = a[1:] if a.startswith("u") else a
        if a not in ("x", "y", "z"):
            raise ValueError(f"Unknown direction {d!r}; use x, y or z")
        out.add(a)
    return out


def _as_int_set(values: Iterable, what: str) -> set[int]:
    """Convert positive integer selections to a validated set.

    Parameters
    ----------
    values : int or iterable
        Single integer or iterable of positive integers.
    what : str
        Description of the values used in validation errors.

    Returns
    -------
    set of int
        Validated positive integers.

    Raises
    ------
    ValueError
        If a value is not a positive integer.
    """
    if isinstance(values, (int,)):
        values = [values]
    out = set()
    for v in values:
        if int(v) != v or int(v) < 1:
            raise ValueError(f"{what} numbers must be positive integers (1-based), got {v!r}")
        out.add(int(v))
    return out


@dataclass
class QoIInfo:
    """Description of the modes, nodes, and directions in a QoI DataFrame.

    Attributes
    ----------
    modes : list of int
        One-based mode identifiers.
    has_frequencies : bool
        Whether frequency columns are present.
    has_mode_shapes : bool
        Whether mode-shape columns are present.
    nodes : list of int
        Node identifiers found in mode-shape columns.
    directions : list of str
        Direction identifiers found in mode-shape columns.
    """
    modes: list[int]
    has_frequencies: bool
    has_mode_shapes: bool
    nodes: list[int] = field(default_factory=list)       # empty without mode shapes
    directions: list[str] = field(default_factory=list)  # empty without mode shapes


def describe_QoI(qoi: pd.DataFrame) -> QoIInfo:
    """Report which modes, nodes and directions a QoI DataFrame contains.

    Parameters
    ----------
    qoi : pandas.DataFrame
        QoI table containing ``f.<mode>`` and/or
        ``S.<mode>.<node>.<axis>`` columns.

    Returns
    -------
    QoIInfo
        Description of the sorted modes, nodes, directions, and available
        frequency or mode-shape data.

    Examples
    --------
    >>> info = describe_QoI(y_df)
    >>> info.modes, info.directions
    ([1, 2, 3, 4], ['x', 'y'])
    """
    parsed = _parse_columns(qoi.columns).values()
    shape_cols = [p for p in parsed if p[0] == "S"]
    has_shapes = bool(shape_cols)
    return QoIInfo(
        modes=sorted({p[1] for p in parsed}),
        has_frequencies=any(p[0] == "f" for p in parsed),
        has_mode_shapes=has_shapes,
        nodes=sorted({p[2] for p in shape_cols}),
        directions=[a for a in ("x", "y", "z") if any(p[3] == a for p in shape_cols)],
    )


def filtered_QoI(
    qoi: pd.DataFrame,
    modes: Iterable[int] | int | None = None,
    directions: Iterable[str] | str | None = None,
    nodes: Iterable[int] | int | None = None,
    include_frequencies: bool = True,
    include_mode_shapes: bool = True,
) -> pd.DataFrame:
    """Select part of a QoI DataFrame by mode, direction and node.

    Parameters
    ----------
    qoi : DataFrame with columns f.<mode> and S.<mode>.<node>.<x|y|z>
    modes : 1-based mode numbers to keep, e.g. [1, 3, 6]. None keeps all.
    directions : mode-shape directions to keep, e.g. ['x'] or "xy" ("ux"
        style also accepted). None keeps all. Frequencies have no direction,
        so this only affects S columns.
    nodes : 1-based node numbers (as in the headers) to keep. None keeps all.
    include_frequencies : keep the f.<mode> columns of the selected modes
    include_mode_shapes : keep the S columns of the selected modes

    Returns
    -------
    DataFrame with the selected columns in their original order, same index.
    Asking for a mode, direction or node that is not in ``qoi`` raises a
    ValueError, so a typo can't silently give an empty selection.

    Example
    -------
    >>> f_y_df = filtered_QoI(y_df, modes=[1, 3, 6], directions=['x'])
    """
    parsed = _parse_columns(qoi.columns)
    present_modes = {p[1] for p in parsed.values()}
    present_dirs = {p[3] for p in parsed.values() if p[0] == "S"}
    present_nodes = {p[2] for p in parsed.values() if p[0] == "S"}

    want_modes = present_modes if modes is None else _as_int_set(modes, "Mode")
    want_dirs = present_dirs if directions is None else _normalize_directions(directions)
    want_nodes = present_nodes if nodes is None else _as_int_set(nodes, "Node")

    problems = []
    if missing := sorted(want_modes - present_modes):
        problems.append(f"modes {missing} not in the data (available: 1..{max(present_modes)})")
    if include_mode_shapes:
        if missing := sorted(want_dirs - present_dirs):
            problems.append(f"directions {missing} not in the data (available: {sorted(present_dirs)})")
        if missing := sorted(want_nodes - present_nodes):
            problems.append(f"nodes {missing[:10]}{' ...' if len(missing) > 10 else ''} not in the "
                            f"data (available: 1..{max(present_nodes)})")
    if problems:
        raise ValueError("; ".join(problems))

    keep = []
    for col, (kind, mode, node, axis) in parsed.items():
        if mode not in want_modes:
            continue
        if kind == "f":
            if include_frequencies:
                keep.append(col)
        elif include_mode_shapes and axis in want_dirs and node in want_nodes:
            keep.append(col)

    return qoi.loc[:, keep].copy()
