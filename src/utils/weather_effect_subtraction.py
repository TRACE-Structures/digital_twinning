"""Utilities for classifying and plotting environmental effects on structural response."""

import matplotlib.dates as mdates
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.transforms import offset_copy
from scipy.special import ndtr




# ---------------------------------------------------------------------- #
#  Effect removal alarm (PredictiveModel and ProbabilisticModel)          #
# ---------------------------------------------------------------------- #
# Validated two-series palette (reference vs. monitoring); the reserved status color
# for outliers always comes with an 'x' marker and a legend entry, never color alone.
REFERENCE_COLOR = '#2a78d6'
MONITORING_COLOR = '#eb6834'
CRITICAL_COLOR = '#d03b3b'
WARNING_COLOR = '#fab219' 
SURFACE = '#fcfcfb'
INK = '#0b0b0b'
INK_SECONDARY = '#52514e'
GRID = '#e4e3df'


def _style_axis(ax):
    """Apply the standard colors and grid style to a Matplotlib axis."""
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(INK_SECONDARY)
    ax.tick_params(colors=INK_SECONDARY, labelsize=8)
    ax.xaxis.label.set_color(INK_SECONDARY)
    ax.yaxis.label.set_color(INK_SECONDARY)


def _x_of(index_like, n):
    """ Time axis if the index is a DatetimeIndex, else the measurement number. """
    return index_like if isinstance(index_like, pd.DatetimeIndex) else np.arange(n)


def _format_x(ax, x, max_ticks=6):
    """Configure a datetime or measurement-number x-axis."""
    if isinstance(x, pd.DatetimeIndex):
        locator = mdates.AutoDateLocator(maxticks=max_ticks)
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
        ax.set_xlabel('Time')
    else:
        ax.set_xlabel('Measurement')


def plot_effect_alert(d2_ref, d2_mon, marg_ref, marg_mon, limit, alpha, z_single, alert, threshold_ratio,
                      xticks=True, reference_is_check=True, method='', figsize=(12, 7.5)):
    ''' Alarm figure of the effect removal, shared by the predictive and probabilistic models.

        Top: control chart of the squared distance d2 = sum_j w_j^2 of the joint
             scores: reference phase (left) and monitoring phase (right, time axis if
             the index is a DatetimeIndex), chi2(D) limit, monitoring outliers marked.
        Bottom left: box plots of the marginal scores per output, reference vs.
             monitoring (box: 25-75 %, whiskers: 1-99 %), with the single-output limits.
             A shifted box shows the direction of a change (damage lowers frequencies).
        Bottom right: histogram of the marginal percentiles u = Phi(z), pooled over the
             outputs (flat on healthy data).

        Parameters
        ----------
        d2_ref, d2_mon : pd.Series
            Squared distances of the reference and monitoring measurements.
        marg_ref, marg_mon : pd.DataFrame
            Marginal normal scores per output.
        limit : float
            chi2(D) limit of d2 at level alpha.
        alpha : float
            Outlier level of a single measurement.
        z_single : float
            |z_j| limit of a single output.
        alert : bool
            Alert status, shown in the title.
        threshold_ratio : float
            Alert threshold of the outlier ratio.
        xticks : bool, optional
            Show the output names on the per-output panel.
        reference_is_check : bool, optional
            True if the reference scores are an independent calibration check
            (probabilistic models). False if the scores are defined relative to the
            reference sample itself (predictive models): its percentiles are flat by
            construction, so its histogram is not drawn.
        method : str, optional
            Name of the method, shown as figure title.

        Returns
        -------
        matplotlib.figure.Figure '''

    fig = plt.figure(figsize=figsize, facecolor=SURFACE, constrained_layout=True)
    grid = fig.add_gridspec(2, 4, height_ratios=[1.15, 1])
    ax_r = fig.add_subplot(grid[0, 0])
    ax_d = fig.add_subplot(grid[0, 1:], sharey=ax_r)
    ax_box = fig.add_subplot(grid[1, :3])
    ax_u = fig.add_subplot(grid[1, 3])
    for ax in (ax_r, ax_d, ax_box, ax_u):
        _style_axis(ax)
    if method:
        fig.suptitle(method, x=0.01, ha='left', fontsize=11, color=INK_SECONDARY)

    # ---- control chart of d2 -------------------------------------------------
    floor = 1e-3                                           # log axis: keep d2 = 0 visible
    x_ref, x_mon = _x_of(d2_ref.index, len(d2_ref)), _x_of(d2_mon.index, len(d2_mon))
    y_ref, y_mon = np.maximum(d2_ref.to_numpy(), floor), np.maximum(d2_mon.to_numpy(), floor)
    outliers = d2_mon.to_numpy() > limit
    D = marg_mon.shape[1]

    ax_r.scatter(x_ref, y_ref, s=8, color=REFERENCE_COLOR, alpha=0.5, linewidths=0)
    ax_d.scatter(x_mon[~outliers], y_mon[~outliers], s=8, color=MONITORING_COLOR, alpha=0.7, linewidths=0,
                 label='Monitoring')
    ax_d.scatter(x_mon[outliers], y_mon[outliers], s=22, marker='x', color=CRITICAL_COLOR, linewidths=1.2,
                 label=f'Outlier ({outliers.sum()})')
    for ax in (ax_r, ax_d):
        ax.axhline(limit, color=INK_SECONDARY, linestyle='--', linewidth=1.2,
                   label=f'Limit $\\chi^2_{{{D}}}$, $\\alpha$={alpha:g}')
    ax_r.set_yscale('log')
    ax_r.set_ylabel('Distance $d^2 = \\sum_j w_j^2$')
    ax_r.set_title('Reference', loc='left', fontsize=10, color=REFERENCE_COLOR, pad=16)
    _format_x(ax_r, x_ref, 3)
    _format_x(ax_d, x_mon, 6)
    plt.setp(ax_d.get_yticklabels(), visible=False)
    # legend in its own row between the title and the axes, so it never hides points
    ax_d.legend(loc='lower left', bbox_to_anchor=(0, 1.0), ncol=3, fontsize=8, frameon=False, labelcolor=INK,
                borderaxespad=0.1, handletextpad=0.4, columnspacing=1.5)
    ratio_ref, ratio_mon = float((d2_ref.to_numpy() > limit).mean()), float(outliers.mean())
    ax_d.set_title(f"Monitoring  ·  {'ALERT' if alert else 'No alert'}: {ratio_mon:.1%} outliers "
                   f"(reference {ratio_ref:.1%}, expected {alpha:.1%}, threshold {threshold_ratio:.1%})",
                   loc='left', fontsize=10, color=CRITICAL_COLOR if alert else INK, pad=16)

    # ---- marginal scores per output ----------------------------------------
    names = list(marg_mon.columns)
    pos = np.arange(len(names))
    width = 0.36

    def box_stats(values):
        """Compute percentile and whisker statistics for a box plot."""
        values = values[np.isfinite(values)]
        q01, q25, q50, q75, q99 = np.quantile(values, [0.01, 0.25, 0.5, 0.75, 0.99])
        return {'med': q50, 'q1': q25, 'q3': q75, 'whislo': q01, 'whishi': q99, 'fliers': []}

    for data, offset, color, label in ((marg_ref, -width / 2 - 0.02, REFERENCE_COLOR, 'Reference'),
                                       (marg_mon, width / 2 + 0.02, MONITORING_COLOR, 'Monitoring')):
        stats = [box_stats(data[c].to_numpy(dtype=float)) for c in names]
        ax_box.bxp(stats, positions=pos + offset, widths=width, showfliers=False, patch_artist=True,
                   boxprops=dict(facecolor=color, edgecolor=SURFACE, linewidth=1),
                   medianprops=dict(color=SURFACE, linewidth=1.6),
                   whiskerprops=dict(color=color, linewidth=1.4), capprops=dict(color=color, linewidth=1.4))
    for sign in (-1, 1):
        ax_box.axhline(sign * z_single, color=INK_SECONDARY, linestyle='--', linewidth=1.2)
    ax_box.axhline(0, color=INK_SECONDARY, linewidth=0.6)

    # label the (at most 3) outputs with the largest monitoring outlier ratio above 2 alpha
    exceed = (marg_mon.abs() > z_single).mean().to_numpy()
    for i in [i for i in np.argsort(exceed)[::-1][:3] if exceed[i] > 2 * alpha]:
        top = np.quantile(marg_mon[names[i]], 0.99)
        ax_box.annotate(f'{exceed[i]:.0%}', (pos[i] + width / 2 + 0.02, top), xytext=(0, 3),
                        textcoords='offset points', ha='center', fontsize=8, color=INK)
    many = len(names) > 8
    ax_box.set_xticks(pos)
    ax_box.set_xticklabels(names if xticks else [], rotation=45 if many else 0, ha='right' if many else 'center',
                           fontsize=8)
    ax_box.set_xlim(-0.6, len(names) - 0.4)
    ax_box.set_ylabel('Marginal score $z_j$')
    ax_box.set_title('Per output (labels: monitoring outlier ratio)', loc='left', fontsize=10, color=INK)
    ax_box.legend(handles=[Patch(color=REFERENCE_COLOR, label='Reference'),
                           Patch(color=MONITORING_COLOR, label='Monitoring'),
                           Line2D([], [], color=INK_SECONDARY, linestyle='--', label=f'Limit $\\pm${z_single:.2f}')],
                  fontsize=8, frameon=False, labelcolor=INK, ncol=3, loc='lower right', bbox_to_anchor=(1, 1.0),
                  borderaxespad=0.1)

    # ---- percentiles ----------------------------------------------------------
    bins = np.linspace(0, 1, 21)
    if reference_is_check:
        ax_u.hist(ndtr(marg_ref.to_numpy(dtype=float)).ravel(), bins=bins, density=True, histtype='step',
                  linewidth=1.8, color=REFERENCE_COLOR, label='Reference')
    ax_u.hist(ndtr(marg_mon.to_numpy(dtype=float)).ravel(), bins=bins, density=True, histtype='step',
              linewidth=1.8, color=MONITORING_COLOR, label='Monitoring')
    ax_u.axhline(1.0, color=INK_SECONDARY, linestyle='--', linewidth=1.2,
                 label='Uniform' if reference_is_check else 'Uniform (= reference)')
    ax_u.set_xlim(0, 1)
    ax_u.set_xlabel('Percentile $u = \\Phi(z_j)$, all outputs')
    ax_u.set_ylabel('Density')
    ax_u.set_title('Percentiles (flat = healthy)', loc='left', fontsize=10, color=INK)
    # legend below the x label, outside the histogram
    ax_u.legend(fontsize=8, frameon=False, labelcolor=INK, ncol=2, loc='upper center', bbox_to_anchor=(0.5, 0),
                bbox_transform=offset_copy(ax_u.transAxes, fig=fig, y=-30, units='points'), columnspacing=1.0)

    plt.close(fig)
    return fig


def time_values(time, *frames):
    ''' Resolve a time argument: a column name is looked up in the given DataFrames
        (in order), anything else (timestamps, numbers, None) is returned unchanged. '''
    if not isinstance(time, str):
        return time
    for frame in frames:
        if isinstance(frame, pd.DataFrame) and time in frame.columns:
            return frame[time]
    raise ValueError(f"No column called '{time}' in the data")


STATES = ('healthy', 'warning', 'alert')


def with_time_index(frame, time):
    ''' frame with the given time as index (timestamps -> DatetimeIndex named 'time');
        time None leaves the index as it is. '''
    if time is None:
        return frame
    axis = _as_axis(time, len(frame))
    frame = frame.copy()
    frame.index = axis if isinstance(axis, pd.DatetimeIndex) else pd.Index(axis)
    frame.index.name = 'time'
    return frame


def classify_states(reference_effects, monitoring_effects, outputs=None, band=(0.01, 0.99), ratio=0.05):
    ''' State of every monitoring value: 'healthy' inside the reference band, 'warning'
        in a warning region (each `ratio` times as wide as the reference band, above and
        below it), 'alert' beyond the warning regions.

        Parameters
        ----------
        reference_effects, monitoring_effects : pd.DataFrame
            Remained effects of the healthy reference and the monitoring data.
        outputs : list of str, optional
            Outputs to classify (default: every monitoring column that the reference has).
        band, ratio :
            See plot_remained_effects_over_time.

        Returns
        -------
        pd.DataFrame
            One column per output with 'healthy', 'warning' or 'alert' (missing values:
            NaN), same index as monitoring_effects.
    '''
    if ratio < 0:
        raise ValueError("ratio must be non-negative")
    if outputs is None:
        outputs = [c for c in monitoring_effects.columns if c in reference_effects.columns]
    missing = [o for o in outputs if o not in monitoring_effects.columns or o not in reference_effects.columns]
    if missing:
        raise ValueError(f"No output(s) called {missing} in both reference and monitoring data")
    states = pd.DataFrame(index=monitoring_effects.index, columns=list(outputs), dtype=object)
    for name in outputs:
        lo, hi = np.nanquantile(reference_effects[name].to_numpy(dtype=float), [band[0], band[1]])
        margin = ratio * (hi - lo)
        values = monitoring_effects[name].to_numpy(dtype=float)
        alerted = (values < lo - margin) | (values > hi + margin)
        warned = ~alerted & ((values < lo) | (values > hi))
        column = np.where(alerted, 'alert', np.where(warned, 'warning', 'healthy')).astype(object)
        column[~np.isfinite(values)] = np.nan
        states[name] = column
    return states


def plot_remained_effects_over_time(reference_effects, monitoring_effects, outputs=None, band=(0.01, 0.99),
                                    max_outputs=6, ratio=0.05, time=None, xlabel=None, state_column='state'):
    ''' Remained (mapped) outputs over time in physical units, one panel per output,
        and the state of every monitoring sample.

        Takes the data after the effect removal (e.g. from get_remained_effects of the
        model). Three zones per output:
        - Reference region (blue): the quantile range `band` of the reference remained
          effects; the dashed line is their median. Samples here are 'healthy'.
        - Warning regions (yellow): one above and one below the reference region, each
          `ratio` times as wide as the reference region. Samples here are orange
          points and 'warning'.
        - Alert space (no background): everything beyond the warning regions. Samples
          here are red 'x' marks and 'alert'.
        The state of a sample is its worst state over all outputs (also those not shown).

        Parameters
        ----------
        reference_effects : pd.DataFrame
            Remained effects of healthy reference data.
        monitoring_effects : pd.DataFrame
            Remained effects of the monitoring data; a DatetimeIndex is used as time axis.
        outputs : list of str, optional
            Outputs to show (default: the first max_outputs columns). The state column
            always uses every output that both data sets have.
        band : tuple of float, optional
            Lower and upper quantile of the reference band (default 1 % - 99 %).
        max_outputs : int, optional
            Number of outputs shown when outputs is None (default 6).
        ratio : float, optional
            Width of each warning region as a fraction of the width of the reference
            region (default 0.05).
        time : array-like, optional
            Time of every monitoring row, for data whose index has no timestamps.
            Timestamps (also strings such as '2025-05-25T00:00') give the same date
            axis as a DatetimeIndex; numbers (e.g. elapsed seconds) are used as they
            are. Default None: the DatetimeIndex of monitoring_effects, else the
            measurement number. Only the axis; the returned data keep their index.
        xlabel : str, optional
            Label of the x axis (default: 'Time' or 'Measurement').
        state_column : str, optional
            Name of the added state column (default 'state').

        Returns
        -------
        fig : matplotlib.figure.Figure
        monitoring_states : pd.DataFrame
            monitoring_effects (same index and values) with the column state_column:
            'healthy', 'warning' or 'alert'.
    '''
    if state_column in monitoring_effects.columns:
        raise ValueError(f"monitoring_effects already has a column '{state_column}'; choose another state_column")
    shown = list(monitoring_effects.columns[:max_outputs]) if outputs is None else list(outputs)
    missing = [o for o in shown if o not in monitoring_effects.columns or o not in reference_effects.columns]
    if missing:
        raise ValueError(f"No output(s) called {missing} in both reference and monitoring data")
    states = classify_states(reference_effects, monitoring_effects, band=band, ratio=ratio)

    n = len(shown)
    fig, axes = plt.subplots(n, 1, figsize=(12, 1.7 * n + 0.9), sharex=True, facecolor=SURFACE,
                             constrained_layout=True, squeeze=False)
    axes = axes[:, 0]
    x = _x_of(monitoring_effects.index, len(monitoring_effects)) if time is None \
        else _as_axis(time, len(monitoring_effects))
    for ax, name in zip(axes, shown):
        _style_axis(ax)
        lo, med, hi = np.nanquantile(reference_effects[name].to_numpy(dtype=float), [band[0], 0.5, band[1]])
        margin = ratio * (hi - lo)
        values = monitoring_effects[name].to_numpy(dtype=float)
        state = states[name].to_numpy()
        normal, warned, alerted = (state == 'healthy'), (state == 'warning'), (state == 'alert')
        ax.axhspan(lo, hi, color=REFERENCE_COLOR, alpha=0.15, linewidth=0,
                   label=f'Reference {band[0]:.0%}-{band[1]:.0%}')
        ax.axhspan(hi, hi + margin, color=WARNING_COLOR, alpha=0.35, linewidth=0,
                   label=f'Warning (±{ratio:.0%} of the reference range)')
        ax.axhspan(lo - margin, lo, color=WARNING_COLOR, alpha=0.35, linewidth=0)
        ax.axhline(med, color=MONITORING_COLOR, linestyle='--', linewidth=1.2, label='Reference median')
        ax.scatter(x[normal], values[normal], s=6, color=REFERENCE_COLOR, alpha=0.7, linewidths=0,
                   label='Monitoring')
        ax.scatter(x[warned], values[warned], s=10, color=MONITORING_COLOR, alpha=0.9, linewidths=0,
                   label='Warning (in the warning region)')
        ax.scatter(x[alerted], values[alerted], s=16, marker='x', color=CRITICAL_COLOR, linewidths=1.0,
                   label='Alert (beyond the warning region)')
        ax.set_ylabel(name, rotation=0, ha='right', va='center', fontsize=9, color=INK)
        ax.text(1.0, 1.0, f'{warned.mean():.1%} warning  ·  {alerted.mean():.1%} alert', transform=ax.transAxes,
                ha='right', va='bottom', fontsize=8, color=INK_SECONDARY)
    axes[0].legend(loc='lower left', bbox_to_anchor=(0, 1.02), ncol=5, fontsize=8, frameon=False, labelcolor=INK)
    _format_x(axes[-1], x)
    if xlabel is not None:
        axes[-1].set_xlabel(xlabel)
    elif time is not None and not isinstance(x, pd.DatetimeIndex):
        axes[-1].set_xlabel('Time')
    fig.suptitle('Remained effects at the reference condition', x=0.01, ha='left', fontsize=11, color=INK_SECONDARY)
    plt.close(fig)

    # worst state over all outputs: alert > warning > healthy
    rank = states.apply(lambda column: column.map({'healthy': 0, 'warning': 1, 'alert': 2})).astype(float)
    worst = rank.max(axis=1)
    monitoring_states = monitoring_effects.copy()
    monitoring_states[state_column] = pd.Series(worst.to_numpy(), index=monitoring_effects.index).map(
        dict(enumerate(STATES)))
    return fig, monitoring_states


# ---------------------------------------------------------------------- #
#  Inputs and outputs over time (no effect removal)                       #
# ---------------------------------------------------------------------- #
# Validated categorical order after the output color (series 1): orange, aqua, yellow,
# magenta, green. Inputs also differ by line style, so they never rely on color alone.
INPUT_COLORS = ('#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300')
INPUT_STYLES = ('-', '--', '-.', ':', (0, (5, 1, 1, 1)))
 
 
def _as_axis(values, n):
    """ Timestamps stay timestamps; numbers (e.g. elapsed seconds) stay numbers. """
    values = pd.Index(values)
    if len(values) != n:
        raise ValueError(f"time has {len(values)} values, the data have {n} rows")
    if pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values):
        return values.to_numpy(dtype=float)
    return pd.DatetimeIndex(pd.to_datetime(values))
 
 
def _time_axis(outputs, inputs, time, n):
    """ Time axis: given values or column name, a DatetimeIndex, a 'time' column, else 0..n-1.
 
        Numeric values (e.g. elapsed seconds) are used as numbers, not as dates.
    """
    if time is not None:
        if isinstance(time, str):
            for frame in (inputs, outputs):
                if time in frame.columns:
                    return _as_axis(frame[time], n)
            raise ValueError(f"No column called '{time}' in inputs or outputs")
        return _as_axis(time, n)
    for frame in (outputs, inputs):
        if isinstance(frame.index, pd.DatetimeIndex):
            return frame.index
    for frame in (inputs, outputs):
        if 'time' in frame.columns:
            return _as_axis(frame['time'], n)
    return np.arange(n)
 
 
def plot_inputs_and_outputs_over_time(outputs, inputs, time=None, output_names=None, input_names=None,
                                      max_outputs=6, flip_negative=True, smooth=None,
                                      scale_quantiles=(0.01, 0.99), point_size=4, sample_interval=None,
                                      xlabel=None):
    ''' Output samples over time with the inputs drawn as curves behind them.
 
        One panel per output. The output samples are points; every input is a curve
        rescaled to the output's range, so input and output can be compared by eye
        (no effect is removed). An input is mapped linearly from its own quantile range
        `scale_quantiles` onto that of the output. With flip_negative, an input that is
        negatively correlated with the output is drawn upside down, so that a strong
        correlation always shows as curves moving together; the legend says so and
        gives the Pearson correlation r.
 
        Parameters
        ----------
        outputs : pd.DataFrame
            Output samples (e.g. measured frequencies), one row per time step.
        inputs : pd.DataFrame
            Input values (e.g. temperature and humidity) with the same rows.
        time : str or array-like, optional
            Time axis: a column name of inputs/outputs, or the values (timestamps, or
            numbers such as elapsed seconds). Default: a DatetimeIndex of outputs or
            inputs, else a 'time' column, else the row number (data without
            timestamps; rows are then matched by position).
        output_names, input_names : list of str, optional
            Columns to show (default: numeric columns; at most max_outputs outputs).
        max_outputs : int, optional
            Number of output panels when output_names is None (default 6).
        flip_negative : bool, optional
            Draw negatively correlated inputs upside down (default True).
        smooth : int or str, optional
            Rolling mean of the input curves: a number of rows (e.g. 24), or a
            duration such as '24h' (needs timestamps or sample_interval). The
            correlation r is always computed from the raw values.
        scale_quantiles : tuple of float, optional
            Quantile range used for the rescaling (default 1 % - 99 %), robust to
            single extreme values.
        point_size : float, optional
            Marker size of the output samples (default 4).
        sample_interval : str, optional
            Spacing of the rows for data without timestamps, e.g. '1h'. Only used to
            turn a duration smooth (e.g. '24h') into a number of rows.
        xlabel : str, optional
            Label of the x axis (default: 'Time' or 'Measurement').
 
        Returns
        -------
        matplotlib.figure.Figure '''
 
    outputs = outputs.to_frame() if isinstance(outputs, pd.Series) else pd.DataFrame(outputs)
    inputs = inputs.to_frame() if isinstance(inputs, pd.Series) else pd.DataFrame(inputs)
    n = len(outputs)
    if len(inputs) != n:
        raise ValueError(f"inputs have {len(inputs)} rows, outputs {n}; they must describe the same time steps")
    if output_names is None:
        output_names = list(outputs.select_dtypes('number').columns[:max_outputs])
    if input_names is None:
        input_names = list(inputs.select_dtypes('number').columns)
    for names, frame, what in ((output_names, outputs, 'outputs'), (input_names, inputs, 'inputs')):
        missing = [c for c in names if c not in frame.columns]
        if missing:
            raise ValueError(f"No column(s) {missing} in {what}")
    if not output_names or not input_names:
        raise ValueError("Nothing to plot: no numeric output or input columns")
    x = _time_axis(outputs, inputs, time, n)
    timed = isinstance(x, pd.DatetimeIndex)
 
    window = smooth
    if isinstance(smooth, str) and not timed:
        if sample_interval is None:
            raise ValueError(f"smooth={smooth!r} is a duration, but the data have no timestamps. Give smooth as a "
                             f"number of rows (e.g. 24 for 24 h of hourly data) or pass sample_interval (e.g. '1h').")
        window = int(round(pd.Timedelta(smooth) / pd.Timedelta(sample_interval)))
    if window is not None and not isinstance(window, str):
        window = int(window)
        if window < 1:
            raise ValueError("smooth must be at least 1 row")
    if timed and isinstance(window, str) and not x.is_monotonic_increasing:
        raise ValueError("A duration smooth needs increasing timestamps; sort the data by time first.")
 
    def curve_values(name):
        """Return raw or smoothed values for one input curve."""
        values = pd.Series(inputs[name].to_numpy(dtype=float), index=x if timed else None)
        if window is not None:
            values = values.rolling(window, min_periods=1, center=True).mean()
        return values.to_numpy()
 
    curves = {name: curve_values(name) for name in input_names}
    raw_inputs = {name: inputs[name].to_numpy(dtype=float) for name in input_names}
 
    k = len(output_names)
    fig, axes = plt.subplots(k, 1, figsize=(12, 2.2 * k + 0.9), sharex=True, facecolor=SURFACE,
                             constrained_layout=True, squeeze=False)
    axes = axes[:, 0]
    for ax, out_name in zip(axes, output_names):
        _style_axis(ax)
        y = outputs[out_name].to_numpy(dtype=float)
        lo, hi = np.nanquantile(y, scale_quantiles)
        for i, in_name in enumerate(input_names):
            raw = raw_inputs[in_name]
            ok = np.isfinite(raw) & np.isfinite(y)
            r = np.corrcoef(raw[ok], y[ok])[0, 1] if ok.sum() > 2 and raw[ok].std() > 0 and y[ok].std() > 0 \
                else np.nan
            vlo, vhi = np.nanquantile(raw, scale_quantiles)
            t = (curves[in_name] - vlo) / (vhi - vlo) if vhi > vlo else np.full(n, 0.5)
            flipped = bool(flip_negative and np.isfinite(r) and r < 0)
            if flipped:
                t = 1.0 - t
            ax.plot(x, lo + t * (hi - lo), color=INPUT_COLORS[i % len(INPUT_COLORS)],
                    linestyle=INPUT_STYLES[i % len(INPUT_STYLES)], linewidth=1.6, alpha=0.9, zorder=1,
                    label=f"{in_name}  (r = {r:+.2f}{', drawn inverted' if flipped else ''})")
        ax.scatter(x, y, s=point_size, color=REFERENCE_COLOR, alpha=0.3 if n > 2000 else 0.6, linewidths=0,
                   zorder=2, label=out_name)
        ax.set_ylabel(out_name, rotation=0, ha='right', va='center', fontsize=9, color=INK)
        leg = ax.legend(loc='lower left', bbox_to_anchor=(0, 1.0), fontsize=8, frameon=False, labelcolor=INK,
                        ncol=len(input_names) + 1, markerscale=2.5, borderaxespad=0.2)
        for handle in leg.legend_handles:
            handle.set_alpha(1)
    _format_x(axes[-1], x)
    if xlabel is not None:
        axes[-1].set_xlabel(xlabel)
    elif not timed and time is not None:
        axes[-1].set_xlabel('Time')
    q_lo, q_hi = scale_quantiles
    fig.suptitle(f'Outputs (points) and inputs (curves, rescaled from their {q_lo:.0%}-{q_hi:.0%} range to that '
                 f'of each output' + (f', rolling mean {smooth}' + ('' if isinstance(smooth, str) else ' rows')
                                      if smooth is not None else '') + ')',
                 x=0.01, ha='left', fontsize=11, color=INK_SECONDARY)
    plt.close(fig)
    return fig
 

