function cg = coarse_grain_spikes(spikes, win, sliding)
% COARSE_GRAIN_SPIKES  Coarse-grain spike trains using sliding or non-sliding windows.
%
% cg = coarse_grain_spikes(spikes, win, sliding)
%
% Inputs:
%   spikes   : N x T binary matrix (N neurons, T time points)
%   win      : window size in samples (integer)
%   sliding  : true  -> sliding window (step = 1)
%              false -> non-sliding window (step = win)
%
% Output:
%   cg       : N x M coarse-grained matrix
%              M depends on sliding vs non-sliding
%
% Example:
%   cg1 = coarse_grain_spikes(spk, 50, false);  % non-sliding
%   cg2 = coarse_grain_spikes(spk, 50, true);   % sliding
%
% Wormulon 2025™

    if nargin < 3
        sliding = false;
    end

    [N, T] = size(spikes);

    if sliding
        %% ---------------------------
        %  Sliding window coarse grain
        %  ---------------------------
        %
        % Output length = T - win + 1
        %
        M = T - win + 1;
        if M < 1
            error('Window too large for sliding mode.');
        end

        cg = zeros(N, M);

        % Efficient cumulative sum method:
        % sum(x[t:t+win-1]) = cumsum(t+win-1) - cumsum(t-1)
        c = [zeros(N,1) cumsum(spikes,2)];

        for t = 1:M
            cg(:,t) = c(:,t+win) - c(:,t);
        end

    else
        %% -------------------------------
        %  Non-sliding window coarse grain
        %  -------------------------------
        %
        % Output length = floor(T / win)
        %
        M = floor(T / win);
        cg = zeros(N, M);

        for k = 1:M
            idx1 = (k-1)*win + 1;
            idx2 = k*win;
            cg(:,k) = sum(spikes(:,idx1:idx2), 2);
        end
    end
end