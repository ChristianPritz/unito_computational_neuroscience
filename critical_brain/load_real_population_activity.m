function [population_activity, dataset_label] = load_real_population_activity( ...
    dataset_choice, analysis_bin_ms, script_dir)

    if dataset_choice == "culture"
        S = load(fullfile(script_dir, 'Culture24DIV23.mat'));
        spike_times = S.data.spikes;
        all_spike_times_ms = cell2mat(cellfun(@(x) double(x(:)) .* S.data.binsize, ...
            spike_times, 'UniformOutput', false));
        dataset_label = sprintf('Culture DIV23 (%d neurons)', S.data.nNeurons);

    elseif dataset_choice == "spike_data"
        spike_table = readmatrix(fullfile(script_dir, '150630_SpikeData.dat'));
        all_spike_times_ms = double(spike_table(:, 1));
        n_neurons = numel(unique(spike_table(:, 2)));
        dataset_label = sprintf('Prefrontal cortex spike data (%d neurons)', n_neurons);

    else
        error('dataset_choice must be "culture" or "spike_data".');
    end

    population_activity = bin_population_activity(all_spike_times_ms, analysis_bin_ms);
end
