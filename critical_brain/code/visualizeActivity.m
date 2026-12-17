function visualizeActivity(activations, branching_data, pause_dt)

if nargin < 2 || isempty(branching_data)
    branching_data = [];
    pause_dt = 0.05;
elseif nargin < 3 && isscalar(branching_data)
    pause_dt = branching_data;
    branching_data = [];
elseif nargin < 3 || isempty(pause_dt)
    pause_dt = 0.05;
end

[N, T, L] = size(activations);

if isempty(branching_data)
    branching_data = compute_branching_trace(activations, N * ones(1, L), min(5, max(T - 1, 1)));
elseif isnumeric(branching_data)
    branching_data = struct( ...
        'raw', branching_data(:)', ...
        'smoothed', branching_data(:)', ...
        'smooth_window', 1, ...
        'layer_sizes', N * ones(1, L), ...
        'layer_fraction', squeeze(sum(activations > 0, 1))' ./ N);
end

if ~isfield(branching_data, 'layer_sizes') || isempty(branching_data.layer_sizes)
    branching_data.layer_sizes = N * ones(1, L);
end
if ~isfield(branching_data, 'layer_fraction') || isempty(branching_data.layer_fraction)
    layer_activity = zeros(T, L);
    for l = 1:L
        n_neurons = branching_data.layer_sizes(l);
        layer_activity(:, l) = squeeze(sum(activations(1:n_neurons, :, l) > 0, 1));
    end
    branching_data.layer_fraction = layer_activity ./ branching_data.layer_sizes;
end
if ~isfield(branching_data, 'raw') || isempty(branching_data.raw)
    branching_data.raw = NaN(1, T);
end
if ~isfield(branching_data, 'smoothed') || isempty(branching_data.smoothed)
    branching_data.smoothed = branching_data.raw;
end

layer_sizes = branching_data.layer_sizes(:)';
state_frame = NaN(N, L);
for l = 1:L
    state_frame(1:layer_sizes(l), l) = activations(1:layer_sizes(l), 1, l);
end

fig = figure('Color', 'w');
tl = tiledlayout(fig, 2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

ax_state = nexttile(tl, [2 1]);
h_img = imagesc(ax_state, state_frame);
set(h_img, 'AlphaData', ~isnan(state_frame));
set(ax_state, 'Color', [0.88 0.88 0.88], 'YDir', 'normal', 'FontSize', 12);
axis(ax_state, 'tight');
xlabel(ax_state, 'Layer');
ylabel(ax_state, 'Neuron');
title(ax_state, 'Network state at t = 1');
colormap(ax_state, [0.95 0.95 0.95; 0.12 0.44 0.73]);
clim(ax_state, [0 1]);
cb = colorbar(ax_state);
cb.Ticks = [0 1];
cb.TickLabels = {'inactive', 'active'};

ax_hist = nexttile(tl);
imagesc(ax_hist, 1:T, 1:L, branching_data.layer_fraction');
set(ax_hist, 'YDir', 'normal', 'FontSize', 12);
xlabel(ax_hist, 'Time step');
ylabel(ax_hist, 'Layer');
title(ax_hist, 'Active fraction per layer');
colormap(ax_hist, parula);
clim(ax_hist, [0 1]);
hold(ax_hist, 'on');
hist_ylim = ylim(ax_hist);
h_hist_cursor = plot(ax_hist, [1 1], hist_ylim, 'w--', 'LineWidth', 1.5);
hold(ax_hist, 'off');

ax_branch = nexttile(tl);
hold(ax_branch, 'on');
h_raw = plot(ax_branch, 1:T, branching_data.raw, '-', 'Color', [0.75 0.75 0.75], 'LineWidth', 1);
h_smooth = plot(ax_branch, 1:T, branching_data.smoothed, '-', 'Color', [0.85 0.33 0.10], 'LineWidth', 2);
h_crit = yline(ax_branch, 1, '--', 'Critical', 'Color', [0.25 0.25 0.25], 'LineWidth', 1);
branch_ylim = local_branch_ylim(branching_data.raw, branching_data.smoothed);
h_branch_cursor = plot(ax_branch, [1 1], branch_ylim, 'k:', 'LineWidth', 1.25);
hold(ax_branch, 'off');
xlim(ax_branch, [1 T]);
ylim(ax_branch, branch_ylim);
xlabel(ax_branch, 'Time step');
ylabel(ax_branch, '\sigma');
title(ax_branch, sprintf('Branching ratio (movmean window = %d)', branching_data.smooth_window));
legend(ax_branch, [h_raw h_smooth h_crit], {'raw', 'smoothed', 'critical'}, 'Location', 'best');
set(ax_branch, 'FontSize', 12);

for t = 1:T
    state_frame(:) = NaN;
    for l = 1:L
        state_frame(1:layer_sizes(l), l) = activations(1:layer_sizes(l), t, l);
    end

    h_img.CData = state_frame;
    h_img.AlphaData = ~isnan(state_frame);
    title(ax_state, sprintf('Network state at t = %d', t));

    set(h_hist_cursor, 'XData', [t t], 'YData', hist_ylim);
    set(h_branch_cursor, 'XData', [t t], 'YData', branch_ylim);

    drawnow;
    pause(pause_dt);
end

end

function limits = local_branch_ylim(raw_trace, smooth_trace)
finite_vals = [raw_trace(~isnan(raw_trace)), smooth_trace(~isnan(smooth_trace)), 1];
if isempty(finite_vals)
    limits = [0 1];
    return
end

lower = min(finite_vals);
upper = max(finite_vals);
padding = max(0.1, 0.1 * (upper - lower + eps));
limits = [lower - padding, upper + padding];
if limits(1) == limits(2)
    limits = limits + [-0.5, 0.5];
end
end
