function branching = compute_branching_trace(activations, layer_sizes, smooth_window)
% COMPUTE_BRANCHING_TRACE Estimate branching ratios from valid diagonal transitions.
%
% Small layered networks can fall silent or saturate. To reduce bias in the
% mean branching ratio, only transitions with a non-silent and non-saturated
% source layer are used, and saturated targets are excluded because their
% offspring count is censored by the layer capacity.

[~, T, n_layers] = size(activations);

if nargin < 3 || isempty(smooth_window)
    smooth_window = min(5, max(T - 1, 1));
end

layer_sizes = reshape(layer_sizes, 1, []);
assert(numel(layer_sizes) == n_layers, 'layer_sizes must match the number of layers.');

layer_activity = zeros(T, n_layers);
for l = 1:n_layers
    n_neurons = layer_sizes(l);
    layer_activity(:, l) = squeeze(sum(activations(1:n_neurons, :, l) > 0, 1));
end

raw = NaN(1, T);
valid_transition = false(n_layers - 1, T);
pre_totals = zeros(1, T);
post_totals = zeros(1, T);

for t = 2:T
    pre_counts = layer_activity(t - 1, 1:(n_layers - 1));
    post_counts = layer_activity(t, 2:n_layers);
    pre_caps = layer_sizes(1:(n_layers - 1));
    post_caps = layer_sizes(2:n_layers);

    valid = (pre_counts > 0) & (pre_counts < pre_caps) & (post_counts < post_caps);
    valid_transition(:, t) = valid(:);

    if any(valid)
        pre_totals(t) = sum(pre_counts(valid));
        post_totals(t) = sum(post_counts(valid));
        raw(t) = post_totals(t) ./ pre_totals(t);
    end
end

if exist('movmean', 'file') == 2
    smoothed = movmean(raw, smooth_window, 'omitnan');
else
    smoothed = local_nanmovmean(raw, smooth_window);
end

all_valid_pre = sum(pre_totals);
if all_valid_pre > 0
    mean_valid = sum(post_totals) / all_valid_pre;
else
    mean_valid = NaN;
end

branching = struct( ...
    'raw', raw, ...
    'smoothed', smoothed, ...
    'mean_valid', mean_valid, ...
    'smooth_window', smooth_window, ...
    'layer_activity', layer_activity, ...
    'layer_fraction', layer_activity ./ layer_sizes, ...
    'layer_sizes', layer_sizes, ...
    'valid_transition', valid_transition, ...
    'pre_totals', pre_totals, ...
    'post_totals', post_totals);

end

function y = local_nanmovmean(x, window_size)
window_size = max(1, round(window_size));
n = numel(x);
y = NaN(size(x));
half_window = floor((window_size - 1) / 2);

for idx = 1:n
    lo = max(1, idx - half_window);
    hi = min(n, idx + (window_size - half_window - 1));
    segment = x(lo:hi);
    mask = ~isnan(segment);
    if any(mask)
        y(idx) = mean(segment(mask));
    end
end
end
