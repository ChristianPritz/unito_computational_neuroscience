function distribution = frequency_distribution(values)

    integer_edges = 0.5:1:(max(values) + 0.5);
    counts = histcounts(values, integer_edges);
    support = 1:max(values);

    keep = counts > 0;
    support_fit = support(keep);
    counts_fit = counts(keep);

    log_coefficients = polyfit(log10(support_fit), log10(counts_fit), 1);
    fitted_log_counts = polyval(log_coefficients, log10(support_fit));

    distribution.raw_values = values;
    distribution.x = support;
    distribution.counts = counts;
    distribution.x_fit = support_fit;
    distribution.counts_fit = counts_fit;
    distribution.fit_counts = 10 .^ fitted_log_counts;
    distribution.slope = log_coefficients(1);
    distribution.exponent = -log_coefficients(1);
    distribution.intercept = log_coefficients(2);
end
