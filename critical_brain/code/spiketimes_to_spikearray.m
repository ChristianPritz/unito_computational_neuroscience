function spikeArray = spiketimes_to_spikearray(spikeTimes)
% SPIKETIMES_TO_SPIKEARRAY Convert spike time lists into a binary spike raster.
%
% Input:
%   spikeTimes :
%       • numeric matrix  (n_neurons × k_spikes)
%       • OR cell array where each cell contains a vector of spike times
%
% Output:
%   spikeArray : n_neurons × T matrix
%       T = max spike time (ms)
%       1 = spike occurred at that millisecond
%
% Chatty upgrade: NOW HANDLES CELL ARRAYS!

    %% ---------- Normalize input to a cell array of spike time vectors ----------
    if isnumeric(spikeTimes)
        % Convert numeric matrix → cell array (row-wise)
        nNeurons = size(spikeTimes,1);
        spikeCell = cell(nNeurons,1);
        for i = 1:nNeurons
            v = spikeTimes(i, :);
            v = v(~isnan(v));       % remove NaNs
            spikeCell{i} = v(:);    % store column vector
        end

    elseif iscell(spikeTimes)
        spikeCell = spikeTimes(:);  % ensure column cell vector
        nNeurons = numel(spikeCell);

        % clean each cell
        for i = 1:nNeurons
            v = spikeCell{i};
            if isempty(v)
                spikeCell{i} = [];
            else
                v = v(:);
                v = v(~isnan(v));
                spikeCell{i} = v;
            end
        end

    else
        error('Input must be either a numeric matrix or a cell array.');
    end

    %% ---------- Determine max spike time over all neurons ----------
    maxT = 0;
    for i = 1:nNeurons
        if ~isempty(spikeCell{i})
            maxT = max(maxT, max(spikeCell{i}));
        end
    end
    maxT = round(maxT);

    if maxT < 1
        error('No valid spike times found.');
    end

    %% ---------- Build the output spike raster ----------
    spikeArray = false(nNeurons, maxT);

    for i = 1:nNeurons
        times = spikeCell{i};
        if isempty(times), continue; end

        % clean + ensure integer bins
        times = round(times);
        times = times(times >= 1 & times <= maxT);

        spikeArray(i, times) = true;
    end

    spikeArray = double(spikeArray);
end
