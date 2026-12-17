function branching = branching_ratio_diagonal(activations, layer_sizes, smooth_window)
% BRANCHING_RATIO_DIAGONAL Branching-ratio summary for diagonal propagation.
%
% INPUTS:
%   activations   : [N x T x L] tensor
%   layer_sizes   : optional number of valid neurons per layer
%   smooth_window : optional moving-average window
%
% OUTPUT:
%   branching : struct returned by COMPUTE_BRANCHING_TRACE

if nargin < 2 || isempty(layer_sizes)
    layer_sizes = size(activations, 1) * ones(1, size(activations, 3));
end

branching = compute_branching_trace(activations, layer_sizes, smooth_window);

end
