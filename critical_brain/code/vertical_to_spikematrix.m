function M = vertical_to_spikematrix(V)

    if size(V,2) ~= 2
        error('Input must be an N×2 array.');
    end

    spikes = V(:,1);
    ids    = V(:,2);

    % Find number of neurons
    nNeurons = max(ids);

    % Find number of time points per neuron
    % assume all neurons have the same number
    countsPerNeuron = histcounts(ids, 1:(nNeurons+1));
    if any(countsPerNeuron ~= countsPerNeuron(1))
        warning('Not all neurons have equal number of time points!');
    end
    T = max(countsPerNeuron);

    % Preallocate output
    M = nan(nNeurons, T);

    % Fill matrix
    for n = 1:nNeurons
        M(n, 1:countsPerNeuron(n)) = spikes(ids == n).';
    end
end