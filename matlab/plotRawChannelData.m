%% ============================================================
% Visualize one selected component from saved CHANNEL x-y dataset
%
% Expected MAT file contents:
%   U        : [Nt, Ny, Nx, 3]
%   x_points : [1 x Nx]
%   y_points : [1 x Ny]
%   times    : [1 x Nt]
%
% Components:
%   1 -> u
%   2 -> v
%   3 -> w
%
% Author: Valeri Mascarilla Guiu
%% ============================================================

clear; close all; clc;

%% -------------------- LOAD FILE --------------------
[fileName, filePath] = uigetfile('*.mat', 'Select channel dataset file');
if isequal(fileName,0)
    error('No file selected.');
end

inFile = fullfile(filePath, fileName);
S = load(inFile);

U = S.U;
x = S.x_points;
y = S.y_points;
times = S.times;

[Nt, Ny, Nx, Nc] = size(U);

fprintf('Loaded file: %s\n', inFile);
fprintf('Size(U) = [%d %d %d %d]\n', Nt, Ny, Nx, Nc);

%% -------------------- USER SETTINGS --------------------
component = 1;      % 1=u, 2=v, 3=w
iPlot     = 1;      % snapshot to show
doAnimate = true;   % true/false
frameStep = 10;     % animate every frameStep
pauseTime = 0.05;   % pause between frames

compNames = {'u','v','w'};
compName = compNames{component};

iPlot = max(1, min(iPlot, Nt));

%% -------------------- EXTRACT COMPONENT --------------------
field = U(:,:,:,component);   % [Nt, Ny, Nx]

fmin = min(field(:));
fmax = max(field(:));

fprintf('Component selected: %s\n', compName);
fprintf('Value range: [%.6f, %.6f]\n', fmin, fmax);

%% -------------------- SINGLE SNAPSHOT --------------------
F0 = squeeze(field(iPlot,:,:));   % [Ny, Nx]

figure('Name', sprintf('%s snapshot', compName), 'Color', 'w');
imagesc(x, y, F0);
set(gca, 'YDir', 'normal');
axis tight;
colorbar;
caxis([fmin fmax]);
xlabel('x');
ylabel('y');
title(sprintf('%s(x,y), snapshot %d, t = %.6f', compName, iPlot, times(iPlot)));

%% -------------------- ANIMATION --------------------
if doAnimate
    Fani = squeeze(field(1,:,:));

    fig = figure('Name', sprintf('Animated %s', compName), 'Color', 'w');
    hImg = imagesc(x, y, Fani);
    set(gca, 'YDir', 'normal');
    axis tight;
    colorbar;
    caxis([fmin fmax]);
    xlabel('x');
    ylabel('y');

    for it = 1:frameStep:Nt
        Fani = squeeze(field(it,:,:));

        set(hImg, 'CData', Fani);
        title(sprintf('%s(x,y,t) | frame %d / %d | t = %.6f', ...
            compName, it, Nt, times(it)));

        drawnow;
        pause(pauseTime);

        if ~ishandle(fig)
            break;
        end
    end
end