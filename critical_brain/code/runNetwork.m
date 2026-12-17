function [activations, branching_ratio, branching_stats] = runNetwork(inputs, biases, W_exc, W_inh, layer_idx, threshold, smooth_window)
% RUNNETWORK (time-persistent, diagonal propagation)
%
% Activity propagates in BOTH time and layer dimension.
% Each layer at time t depends on the previous layer at time t-1.
% Neurons are binary (0/1) and have temporal persistence.
%
% INPUTS:
%   inputs    : (N_input x T) binary input activity
%   biases    : (N x 1) bias vector
%   W_exc     : excitatory adjacency matrix
%   W_inh     : inhibitory adjacency matrix
%   layer_idx : layer neuron indices
%   threshold : activation threshold
%   smooth_window : optional moving-average window for branching ratio
%
% OUTPUTS:
%   activations     : (maxNeurons x T x nLayers)
%   branching_ratio : (1 x T) smoothed branching-ratio trace
%   branching_stats : struct with raw trace, valid transitions, and summary

n_layers = numel(layer_idx);
T = size(inputs,2);

if nargin < 7 || isempty(smooth_window)
    smooth_window = min(5, max(T - 1, 1));
end

% maximum neurons per layer
maxN = max(cellfun(@numel, layer_idx));
layer_sizes = cellfun(@numel, layer_idx(:))';

% activation tensor: neurons x time x layers
activations = zeros(maxN, T, n_layers);

% ---- initialize layer 1 with inputs ----
activations(1:size(inputs,1), :, 1) = inputs > 0;

% ---- propagate diagonally through (t-1, l-1) ----
for t = 2:T
    for l = 2:n_layers
        pre  = layer_idx{l-1};
        post = layer_idx{l};

        prev_activity = activations(1:numel(pre), t-1, l-1);

        net = (W_exc(post, pre) - W_inh(post, pre)) * prev_activity ...
        - biases(post);

        %activations(1:numel(post), t, l) = max(0, net - threshold);
        activations(1:numel(post), t, l) = net > threshold;
    end
end

branching_stats = compute_branching_trace(activations, layer_sizes, smooth_window);
branching_ratio = branching_stats.smoothed;

end
