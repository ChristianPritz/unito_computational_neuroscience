%% 1. ---------------------------------------------------------------------
cd("manifolds")
addpath('code/')
%{
---------------------------------------------------------------------------
    S E C T I O N  1 loading the data
---------------------------------------------------------------------------
Dimensionality reduction and latent activities
load the data 
check what is contained in the data 
To run the sections, click on an section, like the one below and press "Run Section" in the icon bar above. 

RUN THIS SECTION BEFORE ALL OTHERS
%}


load('WT_NoStim.mat');
disp(['There are ', num2str(numel(WT_NoStim)), ' animals stored in this structured array.'])
%THIS 5 animals have different numbers of neurons and different recording
%lengths and framerates

for i=1:5
    disp(['Animal number ', num2str(i), ' has ', num2str(size(WT_NoStim(i).deltaFOverF_bc,1)),' frames, ',num2str(size(WT_NoStim(i).deltaFOverF_bc,2)),' neurons, and a ',num2str(WT_NoStim(i).fps), ' Hz frame rate.'])
end

%This means timepoint 10 in animal one is not equal 
% to equal to time point 10 in animal 2. We cannot 
% simply pool the data for our analysis. 

%% 2. ---------------------------------------------------------------------
%{
---------------------------------------------------------------------------
    S E C T I O N  2  PCA 
---------------------------------------------------------------------------
Let us do a PCR on a single animal 
getting the data
normalizing the data
running the PCR 
plotting the results 
Have a look how much of the neural activities are explained by the first 3 latent activiteis (bar graph) 
and how the different neurons load onto these latent trajectories (bar graphs with neuron annotations)
Can u see differences between neurons and different latent activities?  
%}


close all
%This declares a setting variable used to retrieve the data from the 
% WT_NoStim structured array. it interpolates the the activities to the 
% same framerate 
sttngs.frameRate = 3; % frames per second
sttngs.interval = 1:3000; %this is measured in datapoints 
sttngs.kernelSize = 20; % this is for later smoothing of the latent variables
sttngs.commonNrns = getCommonNeurons(WT_NoStim); %extracting common neurons from all the animals
sttngs.cleanUpNrns = true; %if this is set true, only common neurons will be used
sttngs.property = 'deltaFOverF_bc'; %'derivs.traces' or 'deltaFOverF_bc'

% this allows you to choose from the 5 animals recorded [1-5]
animal_num = 1;

%This function fetches all the variables from structured cell
% activity data, time, behavioral states, neurons
[data,time,states,state_vector,nrns] = getData(WT_NoStim,animal_num,sttngs); % fetching and interpolating

%let us visualize the data 
figure(),imagesc(data)

%this visualizes all the data of animal 1 
%visualizeActivities_2(data,nrns,sttngs.frameRate,36)

%normalizing the data
norm_data = zscore(data, 0, 1); 

%running the PCA:
% rows = smaples: timepoints, observations 
% columns = variables: features
[coeff, score, ~,~, explained] = pca(norm_data', 'NumComponents', 10);


latent = score';
plot_variance_explained(explained,20);
plot_pcs(latent,sttngs);
plot_coeffs(coeff,3,nrns);


%% 3. ---------------------------------------------------------------------
%{
---------------------------------------------------------------------------
    S E C T I O N  3  Temporal evolution of lantent representations
---------------------------------------------------------------------------
%}

close all %preventing figure clutter 

%visualize latent activity over time:
%smooth them a little 
[s_latent] = smoothTrajectory(latent,7);

%with animation
% you can deactivate the animation by setting the frame rate higher than
% 10000
visualize_time(s_latent,state_vector,states,1000);


%% 4. ---------------------------------------------------------------------
%{
---------------------------------------------------------------------------
    S E C T I O N  4  Robustness
---------------------------------------------------------------------------
%}



close all %preventing figure clutter 
numRemoved = [1,5,10,20];

figX = figure();

ctr = 1;

for i = numRemoved

    dat_rem = data;
    killDx = randsample(1:size(data,1), i, false);
    dat_rem(killDx,:) = [];
    % PCA
    norm_dat_i = zscore(dat_rem, 0, 1);
    [coeff_i, score_i, ~, ~, explained_i] = pca(norm_dat_i', 'NumComponents', 10);

    % Plot
    subplot(1, numel(numRemoved), ctr);

    plot3(score_i(:,1), score_i(:,2), score_i(:,3),'LineWidth', 1.5);

    xlabel('PC1');
    ylabel('PC2');
    zlabel('PC3');

    title(sprintf('%d neurons removed', i));

    axis tight;
    view(3);

    axis equal       % Equal unit scaling
    axis square      % Square plotting area
    axis image       % Equal scaling + tight limits
    daspect([1 1 1]) % Explicitly set data aspect ratio

    ctr = ctr + 1;
end


