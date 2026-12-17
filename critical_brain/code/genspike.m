function spike_train = genspike(x, bins)
%SPIKE_TIMING Generate random spikes according to spike-rate vector.
%
%   spike_train = spike_timing(x, bins)
%
%   x    = spike count vector (length = number of timepoints)
%   bins = number of sub-bins inside each timepoint
%
%   Output:
%   spike_train = 1D vector with random spikes placed inside each bin

    nTime = numel(x);
    spike_train = zeros(1, nTime * bins);

    idx = 1;

    for i = 1:nTime
        n_spikes = x(i);

        % Make sure spike number does not exceed bins
        n_spikes = min(n_spikes, bins);

        % Create empty bin
        binvec = zeros(1, bins);

        if n_spikes > 0
            % Random spike positions
            spike_pos = randsample(1:length(binvec), round(n_spikes),false);
            binvec(spike_pos) = 1;
        end

        % Insert into spike train
        spike_train(idx : idx + bins - 1) = binvec;
        idx = idx + bins;
    end
end