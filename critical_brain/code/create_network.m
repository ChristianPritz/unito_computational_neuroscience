function [W_exc, W_inh, layer_idx] = create_sparse_layered_network(layer_sizes, conn_prob, inh_frac,alpha)
% CREATE_SPARSE_LAYERED_NETWORK
% Creates a sparse feedforward layered neural network with excitatory and
% inhibitory adjacency matrices.
%
% INPUTS:
%   layer_sizes : array, number of neurons per layer (e.g. [20 20 20 ...])
%   conn_prob   : scalar in [0,1], probability of connection between layers
%   inh_frac    : scalar in [0,1], fraction of inhibitory connections
%
% OUTPUTS:
%   W_exc       : excitatory weight adjacency matrix (N x N)
%   W_inh       : inhibitory weight adjacency matrix (N x N)
%   layer_idx   : cell array with neuron indices for each layer

assert(conn_prob >= 0 && conn_prob <= 1, 'conn_prob must be in [0,1]');
assert(inh_frac >= 0 && inh_frac <= 1, 'inh_frac must be in [0,1]');

n_layers = numel(layer_sizes);
N = sum(layer_sizes);

% index neurons by layer
layer_idx = cell(n_layers,1);
idx = 1;
for l = 1:n_layers
    layer_idx{l} = idx:(idx + layer_sizes(l) - 1);
    idx = idx + layer_sizes(l);
end

W_exc = zeros(N,N);
W_inh = zeros(N,N);

for l = 1:(n_layers-1)
    pre = layer_idx{l};
    post = layer_idx{l+1};

    % fully connected block
    mask = rand(numel(post), numel(pre)) < conn_prob;

    % split excitatory / inhibitory
    inh_mask = mask & (rand(size(mask)) < inh_frac);
    exc_mask = mask & ~inh_mask;

    % random weights
    % yes, powerlaw baby!!! 
    
    U = rand(size(exc_mask));
    
    % transform to power-law
    W_exc(post, pre) = exc_mask .* (U.^(1/(1-alpha)));
    
    % for inhibitory
    U_inh = rand(size(inh_mask));
    W_inh(post, pre) = inh_mask .* (U_inh.^(1/(1-alpha)));
end
end


