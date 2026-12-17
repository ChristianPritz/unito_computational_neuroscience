

function population_activity = bin_population_activity(all_spike_times_ms, analysis_bin_ms)
    spike_bins = floor(all_spike_times_ms ./ analysis_bin_ms) + 1;
    spike_bins = spike_bins(spike_bins >= 1);
    population_activity = accumarray(spike_bins, 1);
    population_activity = population_activity(:).';
end
