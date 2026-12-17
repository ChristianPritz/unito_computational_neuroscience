function [size_distribution, duration_distribution] = compute_avalanche_distributions(population_activity)

    is_active = population_activity > 0;
    transitions = diff([0, is_active, 0]);

    avalanche_starts = find(transitions == 1);
    avalanche_ends = find(transitions == -1) - 1;

    n_avalanches = numel(avalanche_starts);
    avalanche_sizes = zeros(n_avalanches, 1);
    avalanche_durations = zeros(n_avalanches, 1);

    for k = 1:n_avalanches
        idx_start = avalanche_starts(k);
        idx_end = avalanche_ends(k);

        avalanche_sizes(k) = sum(population_activity(idx_start:idx_end));
        avalanche_durations(k) = idx_end - idx_start + 1;
    end

    size_distribution = frequency_distribution(avalanche_sizes);
    duration_distribution = frequency_distribution(avalanche_durations);
end
