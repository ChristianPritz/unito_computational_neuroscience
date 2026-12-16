%% 1. ---------------------------------------------------------------------
cd("manifolds")
addpath('code/')
%{
---------------------------------------------------------------------------
    S E C T I O N  1 loading the data
---------------------------------------------------------------------------
Dimensionality reduction and latent activities. 
We load the data and check what is contained in the data file.  
To run the sections, click on an section, like the one below and press 
"Run Section" in the icon bar above. 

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
* getting the data
* normalizing the data
* running the PCR 
* plotting the results 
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
visualizeActivities_2(data,nrns,sttngs.frameRate,36)


%this visualizes all the data of animal 1 


%normalizing the data


%running the PCA:
% rows = smaples: timepoints, observations 
% columns = variables: features



%latent = score';
%plot_variance_explained(explained,20);
%plot_pcs(latent,sttngs);
%plot_coeffs(coeff,3,nrns);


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
%define how many neurons we want to remove
numRemoved = [1,5,10,20];

%create a figure to plot the output


%create a loop that iterates over all numRemoved


    %remove the neurons

    % PCA


    % Plot the result in a subplot



