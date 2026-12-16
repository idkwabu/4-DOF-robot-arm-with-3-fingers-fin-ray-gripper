function sim_dume(varargin)
%SIM_DUME Simulate all Dum-E GUI features in Simscape (v2).
% Run from MATLAB:
%   sim_dume
% Optional args: startGui, stopTime, moveDuration, bridgeFile.
%
% GUI (Dum-E.py) publishes simulation_bridge.json. This script follows it in
% one continuous Simulink run (manual/joint/XYZ/keyboard/command/pick&place).
% robot_state.json remains reserved for GUI <-> motor controller only.

if nargin == 1 && isa(varargin{1}, 'Simulink.MSFcnRunTimeBlock')
    setupPoseSource(varargin{1});
    return
end
if nargin == 1 && (ischar(varargin{1}) || (isstring(varargin{1}) && isscalar(varargin{1})))
    if strcmp(char(varargin{1}), 'rebuildSource')
        rebuildSourceModelCommand();
        return
    end
end
runFollower(varargin{:});
end

function runFollower(startGui, stopTime, moveDuration, bridgeFile)
if nargin < 1, startGui = true; end
if nargin < 2, stopTime = 1e6; end
if nargin < 3, moveDuration = 0.05; end % tracking horizon for continuous GUI stream
if nargin < 4, bridgeFile = ''; end
validateattributes(startGui, {'logical','numeric'}, {'scalar'});
validateattributes(stopTime, {'numeric'}, {'scalar','real','positive','finite'});
validateattributes(moveDuration, {'numeric'}, {'scalar','real','positive','finite'});

gripperOpenDeg = 0;
gripperClosedDeg = 59.3;
jointNames = {
    'base_yaw_joint'
    'shoulder_pitch_joint'
    'elbow_pitch_joint'
    'wrist_pitch_joint'
    'wrist_roll_joint'
    'gripper_servo_pivot_joint'
    };

modelFolder = fileparts(mfilename('fullpath'));
addpath(modelFolder);
if isempty(bridgeFile)
    bridgeFile = fullfile(modelFolder, 'simulation_bridge.json');
elseif isstring(bridgeFile) && isscalar(bridgeFile)
    bridgeFile = char(bridgeFile);
elseif ~ischar(bridgeFile) || ~isrow(bridgeFile)
    error('The optional bridge-file argument must be a character vector or scalar string.');
end
previousMessage = currentBridgeMessage(bridgeFile);
previousEventKey = '';
if ~isempty(previousMessage)
    previousEventKey = eventKey(previousMessage);
end

guiFile = fullfile(modelFolder, 'Dum-E.py');
pythonExe = fullfile(modelFolder, '.venv', 'Scripts', 'python.exe');
oldFolder = cd(modelFolder);
folderCleanup = onCleanup(@() cd(oldFolder)); %#ok<NASGU>

if startGui
    if ~isfile(pythonExe) || ~isfile(guiFile)
        error('Could not find Dum-E.py or project Python interpreter in %s.', modelFolder);
    end
    command = sprintf('start "" /D "%s" "%s" "%s"', modelFolder, pythonExe, guiFile);
    [status, output] = system(command);
    if status ~= 0
        error('Could not launch Dum-E.py: %s', output);
    end
end

if startGui || isempty(previousMessage)
    waitForBridgeUpdate(bridgeFile, previousEventKey);
end
% Prefer a message with an explicit ball radius (session_ready/pick&place) so
% the Simscape ball geometry locks to the GUI's session radius.
initialMessage = waitForExplicitRadiusMessage(bridgeFile, 10);
[initialPose, initialMessage] = poseFromBridgeMessage(initialMessage, gripperOpenDeg, gripperClosedDeg, []);

sourceModelName = 'dum_e_simscape_generated';
sourceModelFile = fullfile(modelFolder, [sourceModelName '.slx']);
if bdIsLoaded(sourceModelName) && ~strcmp(get_param(sourceModelName, 'SimulationStatus'), 'stopped')
    error('Stop the existing %s simulation before starting the DUM-E follower.', sourceModelName);
end
if ~isfile(sourceModelFile) || ~isCleanSourceModel(sourceModelName, sourceModelFile)
    fprintf('Rebuilding a clean %s from the URDF...\n', sourceModelName);
    rebuildSourceModel(modelFolder, sourceModelFile);
end

liveModelName = 'dum_e_simscape_live';
liveModelFile = fullfile(modelFolder, [liveModelName '.slx']);
if bdIsLoaded(liveModelName)
    if ~strcmp(get_param(liveModelName, 'SimulationStatus'), 'stopped')
        error('Stop the existing %s simulation before starting the DUM-E follower.', liveModelName);
    end
    close_system(liveModelName, 0);
end
copyfile(sourceModelFile, liveModelFile);
liveModelCleanup = onCleanup(@() stopLiveSimulation(liveModelName)); %#ok<NASGU>
loadLiveModel(liveModelFile);
model = liveModelName;

set_param([model '/MechanismConfiguration'], 'GravityVector', '[0 0 0]');
orientRobotZUp(model);
addPickPlaceScene(model, initialMessage);
configureContinuousInputs(model, jointNames, initialPose, bridgeFile, ...
    gripperOpenDeg, gripperClosedDeg, moveDuration, initialMessage.scene.ball.radius_mm);
set_param(model, 'StopTime', sprintf('%.9g', stopTime), ...
    'EnablePacing', 'on', 'PacingRate', '1', 'MaxStep', '0.01');
Simulink.BlockDiagram.arrangeSystem(model);
save_system(model, liveModelFile);
fprintf('Saved the configured live model: %s\n', liveModelFile);

open_system(model);
fprintf(['Starting Dum-E Simscape simulation from bridge:\n%s\n' ...
    'Gripper 0 (open) -> %.1f deg, 1 (closed) -> %.1f deg on the v2 servo.\n' ...
    'Ball radius: %.1f mm; robot/scene use a Z-up world frame.\n' ...
    'Control from Dum-E.py: Command, Joint angles, XYZ target, Keyboard, Pick & place.\n' ...
    'Gravity is disabled for stable live pose tracking. Press Ctrl+C in MATLAB to stop.\n'], ...
    bridgeFile, gripperOpenDeg, gripperClosedDeg, initialMessage.scene.ball.radius_mm);
sim(model);
end

function setupPoseSource(block)
block.NumDialogPrms = 6;
sampleTime = block.DialogPrm(2).Data;
if sampleTime <= 0 || block.DialogPrm(3).Data <= 0
    error('sim_dume:InvalidTiming', 'SampleTime and MoveDuration must be positive.');
end
% Faster poll keeps up with GUI streaming.
if sampleTime > 0.02
    sampleTime = 0.02;
end
if block.DialogPrm(6).Data < 20 || block.DialogPrm(6).Data > 40
    error('sim_dume:InvalidBallRadius', 'The session ball radius must be between 20 and 40 mm.');
end
n = numTrackedCoordinates();
block.NumInputPorts = 0;
block.NumOutputPorts = 3;
for k = 1:block.NumOutputPorts
    block.OutputPort(k).Dimensions = n;
    block.OutputPort(k).DatatypeID = 0;
    block.OutputPort(k).Complexity = 'Real';
end
block.SampleTimes = [sampleTime 0];
block.SimStateCompliance = 'DefaultSimState';
block.RegBlockMethod('PostPropagationSetup', @configurePoseDworks);
block.RegBlockMethod('Start', @startPoseSource);
block.RegBlockMethod('Outputs', @outputPose);
block.RegBlockMethod('Update', @updatePoseSource);
end

function n = numTrackedCoordinates()
n = 9;
end

function configurePoseDworks(block)
block.NumDworks = 2;
for k = 1:2
    block.Dwork(k).Name = sprintf('poseState%d', k);
    block.Dwork(k).Dimensions = 10*numTrackedCoordinates() + 2;
    block.Dwork(k).DatatypeID = 0;
    block.Dwork(k).Complexity = 'Real';
    block.Dwork(k).UsedAsDiscState = true;
end
end

function startPoseSource(block)
[target, ~, ~] = readTargetPose(block);
duration = min(block.DialogPrm(3).Data, 0.05);
n = numTrackedCoordinates();
state = struct('TargetPose', target, 'StartPose', target, ...
    'StartVelocity', zeros(n,1), 'StartAcceleration', zeros(n,1), 'StartTime', 0, 'Duration', duration);
state = updateTrajectoryCoefficients(state, duration);
packedState = packPoseState(state);
block.Dwork(1).Data = packedState;
block.Dwork(2).Data = packedState;
end

function outputPose(block)
sampleTime = block.DialogPrm(2).Data;
defaultDuration = block.DialogPrm(3).Data;
state = unpackPoseState(block.Dwork(1).Data);
simTime = block.CurrentTime;
duration = state.Duration;
if ~(isnumeric(duration) && isscalar(duration) && isfinite(duration) && duration > 0)
    duration = min(defaultDuration, 0.05);
end
[position, velocity, acceleration] = evaluateTrajectory(state, simTime, duration);
if simTime - state.StartTime >= duration
    [target, attached, dt] = waitForTargetChange(block, state.TargetPose, sampleTime);
else
    [target, attached, dt] = readTargetPose(block);
end
if any(abs(target - state.TargetPose) > 1e-10)
    duration = min(defaultDuration, dt);
    if ~(isnumeric(duration) && isscalar(duration) && isfinite(duration) && duration > 0)
        duration = 0.05;
    end
    state.StartPose = position;
    state.StartVelocity = velocity;
    state.StartAcceleration = acceleration;
    state.TargetPose = target;
    state.StartTime = simTime;
    state.Duration = duration;
    state = updateTrajectoryCoefficients(state, duration);
    [position, velocity, acceleration] = evaluateTrajectory(state, simTime, duration);
end
if attached
    [position(7:9), velocity(7:9), acceleration(7:9)] = ...
        pickPlaceAttachedBallKinematics(position(1:6), velocity(1:6), acceleration(1:6));
end
block.Dwork(2).Data = packPoseState(state);
block.OutputPort(1).Data = position;
block.OutputPort(2).Data = velocity;
block.OutputPort(3).Data = acceleration;
end

function updatePoseSource(block)
block.Dwork(1).Data = block.Dwork(2).Data;
end

function packedState = packPoseState(state)
n = numTrackedCoordinates();
if ~isfield(state,'Duration'); state.Duration = 0.05; end
packedState = [state.TargetPose(:); state.StartPose(:); state.StartVelocity(:); ...
    state.StartAcceleration(:); state.C0(:); state.C1(:); state.C2(:); state.C3(:); ...
    state.C4(:); state.C5(:); state.StartTime; state.Duration];
if numel(packedState) ~= 10*n + 2
    error('sim_dume:StatePacking', 'Unexpected packed pose state size.');
end
end

function state = unpackPoseState(packedState)
packedState = packedState(:);
n = numTrackedCoordinates();
if numel(packedState) == 10*n + 1
    duration = 0.05;
else
    duration = packedState(10*n + 2);
end
state.TargetPose = packedState(1:n);
state.StartPose = packedState(n + (1:n));
state.StartVelocity = packedState(2*n + (1:n));
state.StartAcceleration = packedState(3*n + (1:n));
state.C0 = packedState(4*n + (1:n));
state.C1 = packedState(5*n + (1:n));
state.C2 = packedState(6*n + (1:n));
state.C3 = packedState(7*n + (1:n));
state.C4 = packedState(8*n + (1:n));
state.C5 = packedState(9*n + (1:n));
state.StartTime = packedState(10*n + 1);
state.Duration = duration;
end

function [target, attached, dt] = waitForTargetChange(block, currentTarget, sampleTime)
while true
    [target, attached, dt] = readTargetPose(block);
    if any(abs(target - currentTarget) > 1e-10)
        return;
    end
    pause(min(sampleTime, 0.02));
end
end

function [target, attached, dt] = readTargetPose(block)
stateFile = block.DialogPrm(1).Data;
openDeg = block.DialogPrm(4).Data;
closedDeg = block.DialogPrm(5).Data;
expectedRadiusMm = block.DialogPrm(6).Data;
% Radius is locked to the Simscape model geometry; always force it.
[target, message] = readDumePose(stateFile, openDeg, closedDeg, expectedRadiusMm);
attached = isBallAttached(message);
dt = 0.05;
if isfield(message, 'timestamp_unix') && isnumeric(message.timestamp_unix) && isscalar(message.timestamp_unix)
    ts = double(message.timestamp_unix);
    persistent lastTs
    if isempty(lastTs) || ts <= lastTs
        dt = 0.05;
    else
        dt = min(0.10, max(0.02, ts - lastTs));
    end
    lastTs = ts;
end
end

function attached = isBallAttached(message)
phase = 'pick';
if isfield(message, 'waypoint') && isstruct(message.waypoint) && isfield(message.waypoint, 'ball_phase')
    phase = normalizeChar(message.waypoint.ball_phase);
end
if ~any(strcmp(phase, {'pick', 'gripper', 'drop'}))
    error('SimulationBridge:InvalidMessage', 'Bridge ball_phase must be "pick", "gripper", or "drop".');
end
attached = strcmp(phase, 'gripper');
end

function state = updateTrajectoryCoefficients(state, duration)
displacement = state.TargetPose - state.StartPose;
state.C0 = state.StartPose;
state.C1 = duration*state.StartVelocity;
state.C2 = 0.5*duration^2*state.StartAcceleration;
state.C3 = 10*displacement - 6*state.C1 - 1.5*duration^2*state.StartAcceleration;
state.C4 = -15*displacement + 8*state.C1 + 1.5*duration^2*state.StartAcceleration;
state.C5 = 6*displacement - 3*state.C1 - 0.5*duration^2*state.StartAcceleration;
end

function [position, velocity, acceleration] = evaluateTrajectory(state, simTime, duration)
elapsed = simTime - state.StartTime;
if elapsed >= duration
    position = state.TargetPose;
    velocity = zeros(numel(state.TargetPose),1);
    acceleration = zeros(numel(state.TargetPose),1);
    return;
end
u = max(0, elapsed/duration);
position = state.C0 + state.C1*u + state.C2*u^2 + state.C3*u^3 + state.C4*u^4 + state.C5*u^5;
velocity = (state.C1 + 2*state.C2*u + 3*state.C3*u^2 + 4*state.C4*u^3 + 5*state.C5*u^4)/duration;
acceleration = (2*state.C2 + 6*state.C3*u + 12*state.C4*u^2 + 20*state.C5*u^3)/duration^2;
end

function configureContinuousInputs(model, jointNames, initialPose, stateFile, ...
        gripperOpenDeg, gripperClosedDeg, moveDuration, initialBallRadiusMm)
for k = 1:numel(jointNames)
    joint = [model '/' jointNames{k}];
    set_param(joint, ...
        'MotionActuationMode', 'InputMotion', ...
        'TorqueActuationMode', 'ComputedTorque', ...
        'PositionTargetSpecify', 'on', ...
        'PositionTargetPriority', 'High', ...
        'PositionTargetValue', sprintf('%.16g', initialPose(k)), ...
        'PositionTargetValueUnits', 'rad');
    if strcmp(jointNames{k}, 'shoulder_pitch_joint')
        set_param(joint, ...
            'LowerLimitSpecify', 'on', 'LowerLimitBound', sprintf('%.16g', -pi/2), 'LowerLimitBoundUnits', 'rad', ...
            'UpperLimitSpecify', 'on', 'UpperLimitBound', sprintf('%.16g', pi/2), 'UpperLimitBoundUnits', 'rad');
    end
end
ballJointNames = {'DumeBallXJoint','DumeBallYJoint','DumeBallZJoint'};
for k = 1:numel(ballJointNames)
    joint = [model '/' ballJointNames{k}];
    set_param(joint, ...
        'MotionActuationMode', 'InputMotion', ...
        'TorqueActuationMode', 'ComputedTorque', ...
        'PositionTargetSpecify', 'on', ...
        'PositionTargetPriority', 'High', ...
        'PositionTargetValue', sprintf('%.16g', initialPose(6+k)), ...
        'PositionTargetValueUnits', 'm');
end
set_param(model, 'SimulationCommand', 'update');

stateFileExpr = [char(39) strrep(stateFile, char(39), [char(39) char(39)]) char(39)];
parameters = sprintf('%s, %.16g, %.16g, %.16g, %.16g, %.16g', ...
    stateFileExpr, 0.02, min(moveDuration, 0.05), gripperOpenDeg, gripperClosedDeg, initialBallRadiusMm);
add_block('simulink/User-Defined Functions/Level-2 MATLAB S-Function', ...
    [model '/DumeLivePoseSource'], 'FunctionName', 'sim_dume', 'Parameters', parameters, 'Position', [700 80 850 150]);
add_block('simulink/Signal Routing/Demux', [model '/DumeSplitPosition'], 'Outputs', num2str(numTrackedCoordinates()), 'Position', [890 75 895 260]);
add_block('simulink/Signal Routing/Demux', [model '/DumeSplitVelocity'], 'Outputs', num2str(numTrackedCoordinates()), 'Position', [890 285 895 470]);
add_block('simulink/Signal Routing/Demux', [model '/DumeSplitAcceleration'], 'Outputs', num2str(numTrackedCoordinates()), 'Position', [890 495 895 680]);

sourcePorts = get_param([model '/DumeLivePoseSource'], 'PortHandles');
splitNames = {'DumeSplitPosition','DumeSplitVelocity','DumeSplitAcceleration'};
for k = 1:3
    splitPorts = get_param([model '/' splitNames{k}], 'PortHandles');
    add_line(model, sourcePorts.Outport(k), splitPorts.Inport(1), 'autorouting', 'on');
end

q = get_param([model '/DumeSplitPosition'], 'PortHandles');
qd = get_param([model '/DumeSplitVelocity'], 'PortHandles');
qdd = get_param([model '/DumeSplitAcceleration'], 'PortHandles');

servoTau = max(0.01, moveDuration/10);
den = sprintf('[%s %s %s 1]', sprintf('%.16g', servoTau^3), sprintf('%.16g', 3*servoTau^2), sprintf('%.16g', 3*servoTau));
numerators = {'[1]', '[1 0]', '[1 0 0]'};
servoFilterPorts = cell(1,3);
for k = 1:3
    filterPath = [model '/DumeServoFilter' num2str(k)];
    add_block('simulink/Continuous/Transfer Fcn', filterPath, 'Numerator', numerators{k}, 'Denominator', den, 'Position', [1000 610+70*k 1110 645+70*k]);
    servoFilterPorts{k} = get_param(filterPath, 'PortHandles');
    add_line(model, q.Outport(numel(jointNames)), servoFilterPorts{k}.Inport(1), 'autorouting', 'on');
end

for k = 1:numel(jointNames)
    jointName = jointNames{k};
    y = 90 + 120*(k-1);
    converter = [model '/dumeRadians_' jointName];
    add_block('nesl_utility/Simulink-PS Converter', converter, 'Unit', 'rad', ...
        'FilteringAndDerivatives', 'provide', 'UdotUserProvided', '2', 'Position', [1010 y 1085 y+55]);
    converterPorts = get_param(converter, 'PortHandles');
    jointPorts = get_param([model '/' jointName], 'PortHandles');
    if k == numel(jointNames)
        for f = 1:3
            add_line(model, servoFilterPorts{f}.Outport(1), converterPorts.Inport(f), 'autorouting', 'on');
        end
    else
        add_line(model, q.Outport(k), converterPorts.Inport(1), 'autorouting', 'on');
        add_line(model, qd.Outport(k), converterPorts.Inport(2), 'autorouting', 'on');
        add_line(model, qdd.Outport(k), converterPorts.Inport(3), 'autorouting', 'on');
    end
    add_line(model, converterPorts.RConn(1), jointPorts.LConn(2), 'autorouting', 'on');
end
for k = 1:numel(ballJointNames)
    channel = numel(jointNames) + k;
    jointName = ballJointNames{k};
    converter = [model '/dumeMeters_' jointName];
    y = 90 + 100*(k-1);
    add_block('nesl_utility/Simulink-PS Converter', converter, 'Unit', 'm', ...
        'FilteringAndDerivatives', 'provide', 'UdotUserProvided', '2', 'Position', [1370 y 1445 y+55]);
    converterPorts = get_param(converter, 'PortHandles');
    jointPorts = get_param([model '/' jointName], 'PortHandles');
    add_line(model, q.Outport(channel), converterPorts.Inport(1), 'autorouting', 'on');
    add_line(model, qd.Outport(channel), converterPorts.Inport(2), 'autorouting', 'on');
    add_line(model, qdd.Outport(channel), converterPorts.Inport(3), 'autorouting', 'on');
    add_line(model, converterPorts.RConn(1), jointPorts.LConn(2), 'autorouting', 'on');
end
set_param(model, 'SimulationCommand', 'update');
end

function [pose, message] = readDumePose(stateFile, gripperOpenDeg, gripperClosedDeg, forcedBallRadiusMm)
if nargin < 4
    forcedBallRadiusMm = [];
end
message = readBridgeMessage(stateFile);
persistent lastGoodMessage
if isempty(lastGoodMessage)
    lastGoodMessage = message;
end
% Preserve last-known pick/place context for continuous pose-only samples.
if (~isfield(message,'scene') || ~isstruct(message.scene) || ~isfield(message.scene,'ball')) && isfield(lastGoodMessage,'scene')
    message.scene = lastGoodMessage.scene;
end
if (~isfield(message,'waypoint') || ~isstruct(message.waypoint) || ~isfield(message.waypoint,'ball_phase')) && isfield(lastGoodMessage,'waypoint')
    message.waypoint = lastGoodMessage.waypoint;
end
[pose, message] = poseFromBridgeMessage(message, gripperOpenDeg, gripperClosedDeg, forcedBallRadiusMm);
lastGoodMessage = message;
end

function [pose, message] = poseFromBridgeMessage(message, gripperOpenDeg, gripperClosedDeg, forcedBallRadiusMm)
if nargin < 4
    forcedBallRadiusMm = [];
end
% Continuous pose samples may omit scene/waypoint; provide defaults and
% preserve last-known context in the caller.
if ~isfield(message, 'scene') || ~isstruct(message.scene) || ~isfield(message.scene, 'ball') || ~isstruct(message.scene.ball)
    message.scene = struct('ball', struct('radius_mm', forcedBallRadiusMm, 'center_mm', [0 0 forcedBallRadiusMm], 'spawn_center_mm', [0 0 forcedBallRadiusMm], 'phase', 'pick'));
end
if ~isfield(message, 'waypoint') || ~isstruct(message.waypoint) || ~isfield(message.waypoint, 'ball_phase')
    message.waypoint = struct('index', 0, 'name', 'Pose', 'ball_phase', 'pick');
end
if ~isempty(forcedBallRadiusMm) && isfield(message.scene, 'ball') && ...
        (~isfield(message.scene.ball, 'radius_explicit') || ~message.scene.ball.radius_explicit)
    message.scene.ball.radius_mm = forcedBallRadiusMm;
    if isfield(message.scene.ball, 'center_mm') && numel(message.scene.ball.center_mm) == 3
        c = message.scene.ball.center_mm(:)';
        c(3) = forcedBallRadiusMm;
        message.scene.ball.center_mm = c;
    end
end
state = message.pose_deg;
fields = {'base','joint1','joint2','joint3','gripper_roll','gripper'};
ranges = [-180 180; 0 180; -150 150; -120 120; -180 180; 0 1];
values = zeros(1, numel(fields));
for k = 1:numel(fields)
    name = fields{k};
    if ~isfield(state, name) || ~isnumeric(state.(name)) || ~isscalar(state.(name)) || ~isfinite(state.(name))
        error('DumePose:InvalidJoint', 'DUM-E pose has an invalid or out-of-range "%s" value.', name);
    end
    value = state.(name);
    if k == numel(fields) && value > 1
        value = 1 - value / 100; % legacy opening percent -> closure
    end
    if value < ranges(k,1) || value > ranges(k,2)
        error('DumePose:InvalidJoint', 'DUM-E pose has an invalid or out-of-range "%s" value.', name);
    end
    values(k) = value;
end
armPoseDeg = values(1:5) .* [-1 1 1 1 1] + [0 -90 0 0 0];
gripperServoDeg = gripperClosureToServoDeg(values(6), gripperOpenDeg, gripperClosedDeg);
ballCenter = message.scene.ball.center_mm;
if ~isnumeric(ballCenter) || numel(ballCenter) ~= 3 || any(~isfinite(ballCenter(:)))
    error('DumePose:InvalidBall', 'The bridge ball center must contain three finite millimetre values.');
end
radius = message.scene.ball.radius_mm;
if ~isnumeric(radius) || ~isscalar(radius) || ~isfinite(radius) || radius < 20 || radius > 40
    error('DumePose:InvalidBall', 'The bridge ball radius must be between 20 and 40 mm.');
end
pose = [deg2rad([armPoseDeg gripperServoDeg]).'; guiPointToWorld(ballCenter(:))];
end

function message = readBridgeMessage(stateFile)
lastError = [];
for attempt = 1:5
    try
        raw = jsondecode(fileread(stateFile));
        message = normalizeBridgeMessage(raw);
        return
    catch exception
        lastError = exception;
        pause(0.01);
    end
end
error('SimulationBridge:ReadFailed', 'Could not read bridge file %s: %s', stateFile, lastError.message);
end

function message = normalizeBridgeMessage(raw)
if ~isstruct(raw) || ~isscalar(raw)
    error('SimulationBridge:InvalidMessage', 'Bridge message must be a JSON object.');
end
if ~isfield(raw, 'protocol_version') || ~isnumeric(raw.protocol_version) || raw.protocol_version ~= 1
    error('SimulationBridge:InvalidMessage', 'Bridge message does not match simulation protocol version 1.');
end
if ~isfield(raw, 'event_type')
    error('SimulationBridge:InvalidMessage', 'Bridge message must include event_type.');
end
message = raw;
message.event_type = normalizeChar(message.event_type);
if ~isfield(message, 'pose_deg') || ~isstruct(message.pose_deg) || ~isscalar(message.pose_deg)
    error('SimulationBridge:InvalidMessage', 'Bridge message must include pose_deg.');
end
if ~isfield(message, 'waypoint') || ~isstruct(message.waypoint) || ~isscalar(message.waypoint)
    message.waypoint = struct('index', 0, 'name', 'Pose', 'ball_phase', 'pick');
end
if ~isfield(message.waypoint, 'ball_phase')
    message.waypoint.ball_phase = 'pick';
end
message.waypoint.ball_phase = normalizeChar(message.waypoint.ball_phase);
if ~isfield(message, 'scene') || ~isstruct(message.scene) || ~isscalar(message.scene)
    message.scene = defaultScene(message.pose_deg);
end
if ~isfield(message.scene, 'ball') || ~isstruct(message.scene.ball) || ~isscalar(message.scene.ball)
    message.scene.ball = defaultScene(message.pose_deg).ball;
end
ball = message.scene.ball;
ball.radius_explicit = isfield(ball, 'radius_mm') && isnumeric(ball.radius_mm) && isscalar(ball.radius_mm) && isfinite(ball.radius_mm);
if ~ball.radius_explicit
    ball.radius_mm = 30.0;
end
if ~isfield(ball, 'center_mm') || ~isnumeric(ball.center_mm) || numel(ball.center_mm) ~= 3 || any(~isfinite(ball.center_mm(:)))
    % Pose-only update: park ball at a safe default position.
    ball.center_mm = [200.0, 0.0, ball.radius_mm];
end
message.scene.ball = ball;
if ~isfield(message.scene, 'destination') || ~isstruct(message.scene.destination)
    message.scene.destination = defaultScene(message.pose_deg).destination;
end
end

function scene = defaultScene(~)
scene = struct();
scene.coordinate_frame = 'gui_world_xyz_up';
scene.units = 'mm';
scene.ball = struct('radius_mm', 30.0, 'spawn_center_mm', [200.0 0.0 30.0], 'center_mm', [200.0 0.0 30.0], 'phase', 'pick');
scene.destination = struct( ...
    'ball_center_mm', [400.0 100.0 70.0], ...
    'zone_center_xy_mm', [400.0 100.0], ...
    'surface_z_mm', 40.0, ...
    'size_mm', [140.0 120.0], ...
    'rim_height_mm', 25.0);
end

function point = guiPointToWorld(pointMm)
point = pointMm(:) / 1000;
end

function [ballPosition, ballVelocity, ballAcceleration] = ...
        pickPlaceAttachedBallKinematics(pose, velocity, acceleration)
% Return the grip-point motion in world XYZ for the local CAD-matched arm.
% Visual-only contact offset along tool axis (mm). Positive moves ball toward
% the fingers/tip direction relative to the analytical grip point.
% Negative seats the ball deeper into the palm (toward wrist/mount).
ballContactOffsetMm = -6.0;
pose = pose(:);
velocity = velocity(:);
acceleration = acceleration(:);
if numel(pose) < 4 || numel(velocity) < 4 || numel(acceleration) < 4 || ...
        any(~isfinite(pose(1:4))) || any(~isfinite(velocity(1:4))) || ...
        any(~isfinite(acceleration(1:4)))
    error('SimulationBridge:InvalidPose', ...
        'Attached-ball kinematics requires four finite arm coordinates.');
end

% Simscape coordinates map to Tk angles as base=-q1, shoulder=q2+90 deg.
base = -pose(1);
shoulder = pose(2) + pi/2;
elbow = pose(3);
wrist = pose(4);
baseRate = -velocity(1);
shoulderRate = velocity(2);
elbowRate = velocity(3);
wristRate = velocity(4);
baseAcceleration = -acceleration(1);
shoulderAcceleration = acceleration(2);
elbowAcceleration = acceleration(3);
wristAcceleration = acceleration(4);

lengths = [0.400, 0.300, 0.4003360257317];
angles = [shoulder, shoulder + elbow, shoulder + elbow + wrist];
rates = [shoulderRate, shoulderRate + elbowRate, shoulderRate + elbowRate + wristRate];
angularAccelerations = [shoulderAcceleration, shoulderAcceleration + elbowAcceleration, ...
    shoulderAcceleration + elbowAcceleration + wristAcceleration];

wristTotal = shoulder + elbow + wrist;
radial = sum(lengths .* cos(angles));
height = 0.150 + sum(lengths .* sin(angles));
radialRate = -sum(lengths .* sin(angles) .* rates);
heightRate = sum(lengths .* cos(angles) .* rates);
radialAcceleration = -sum(lengths .* (cos(angles) .* rates.^2 + sin(angles) .* angularAccelerations));
heightAcceleration = sum(lengths .* (-sin(angles) .* rates.^2 + cos(angles) .* angularAccelerations));

baseCos = cos(base);
baseSin = sin(base);
toolAxis = [cos(wristTotal) * baseCos; cos(wristTotal) * baseSin; sin(wristTotal)];
ballPosition = [radial * baseCos; radial * baseSin; height] + (ballContactOffsetMm/1000) * toolAxis;
ballVelocity = [radialRate * baseCos - radial * baseSin * baseRate; ...
    radialRate * baseSin + radial * baseCos * baseRate; heightRate];
ballAcceleration = [(radialAcceleration - radial * baseRate^2) * baseCos - ...
    (2 * radialRate * baseRate + radial * baseAcceleration) * baseSin; ...
    (radialAcceleration - radial * baseRate^2) * baseSin + ...
    (2 * radialRate * baseRate + radial * baseAcceleration) * baseCos; ...
    heightAcceleration];
end

function message = currentBridgeMessage(stateFile)
message = [];
if ~isfile(stateFile)
    return
end
try
    message = readBridgeMessage(stateFile);
catch
    message = [];
end
end

function key = eventKey(message)
key = '';
if isempty(message) || ~isstruct(message)
    return
end
if isfield(message, 'sequence_id') && isfield(message, 'event_id')
    try
        key = sprintf('%s#%g', normalizeChar(message.sequence_id), double(message.event_id));
        return
    catch
    end
end
% Pose-only messages may not have sequence/event ids.
try
    pose = message.pose_deg;
    key = sprintf('pose:%g,%g,%g,%g,%g,%g', pose.base, pose.joint1, pose.joint2, pose.joint3, pose.gripper_roll, pose.gripper);
catch
    key = '';
end
end

function waitForBridgeUpdate(stateFile, previousEventKey)
fprintf('Waiting for simulation bridge update in %s ...\n', stateFile);
while true
    message = currentBridgeMessage(stateFile);
    if ~isempty(message)
        key = eventKey(message);
        if ~strcmp(key, previousEventKey)
            return
        end
    end
    pause(0.1);
end
end

function message = waitForExplicitRadiusMessage(stateFile, timeoutSeconds)
% Pick&place publishes session_ready with the locked radius; pose-only
% updates do not carry radius. Prefer session_ready/explicit-radius message.
deadline = tic;
message = [];
fallback = [];
while toc(deadline) < timeoutSeconds
    candidate = currentBridgeMessage(stateFile);
    if ~isempty(candidate)
        fallback = candidate;
        if isfield(candidate, 'scene') && isstruct(candidate.scene) && ...
                isfield(candidate.scene, 'ball') && isstruct(candidate.scene.ball) && ...
                isfield(candidate.scene.ball, 'radius_mm') && ...
                isnumeric(candidate.scene.ball.radius_mm) && isscalar(candidate.scene.ball.radius_mm)
            eventType = '';
            if isfield(candidate, 'event_type')
                eventType = normalizeChar(candidate.event_type);
            end
            if strcmp(eventType, 'session_ready')
                message = candidate;
                return
            end
            if any(strcmp(eventType, {'sequence_started','waypoint','sequence_completed','sequence_stopped'}))
                message = candidate; % use but keep waiting briefly for session_ready? no
                return
            end
        end
    end
    pause(0.05);
end
% No explicit-radius message seen. If we have a pose-only fallback, use it
% (default radius will be applied) but keep waiting a short extra moment for
% session_ready which may be published right after GUI startup.
extraDeadline = tic;
while toc(extraDeadline) < 5
    candidate = currentBridgeMessage(stateFile);
    if ~isempty(candidate)
        eventType = '';
        if isfield(candidate, 'event_type')
            try eventType = normalizeChar(candidate.event_type); catch, end
        end
        if strcmp(eventType, 'session_ready')
            message = candidate;
            return
        end
        fallback = candidate;
    end
    pause(0.05);
end
if isempty(message)
    message = fallback;
end
if isempty(message)
    message = readBridgeMessage(stateFile);
end
end

function text = normalizeChar(value)
if isstring(value) && isscalar(value)
    text = char(value);
elseif ischar(value)
    text = value;
else
    error('SimulationBridge:InvalidMessage', 'Expected a text value.');
end
end

function orientRobotZUp(model)
worldPorts = get_param([model '/World'], 'PortHandles');
basePorts = get_param([model '/base_link'], 'PortHandles');
baseLine = get_param(basePorts.LConn(1), 'Line');
if baseLine == -1
    error('DumeModel:MissingBaseFrame', 'Cannot find the World-to-base frame connection.');
end
delete_line(baseLine);
transform = [model '/DumeRobotToZUp'];
add_block('sm_lib/Frames and Transforms/Rigid Transform', transform, 'Position', [300 500 360 560]);
set_param(transform, 'RotationMethod', 'RotationMatrix', 'RotationMatrix', mat2str([0 0 1; 1 0 0; 0 1 0], 16), ...
    'TranslationMethod', 'Cartesian', 'TranslationCartesianOffset', '[0 0 0]', 'TranslationCartesianOffsetUnits', 'm');
transformPorts = get_param(transform, 'PortHandles');
add_line(model, worldPorts.RConn(1), transformPorts.LConn(1), 'autorouting', 'on');
add_line(model, transformPorts.RConn(1), basePorts.LConn(1), 'autorouting', 'on');
set_param(model, 'SimulationCommand', 'update');
end

function addPickPlaceScene(model, message)
radiusMeters = message.scene.ball.radius_mm / 1000;
destination = message.scene.destination;
zoneCenter = destination.zone_center_xy_mm;
surfaceHeight = destination.surface_z_mm;
zoneSize = destination.size_mm;
rimHeight = destination.rim_height_mm;
if ~isnumeric(zoneCenter) || numel(zoneCenter) ~= 2 || any(~isfinite(zoneCenter(:))) || ...
        ~isnumeric(zoneSize) || numel(zoneSize) ~= 2 || any(~isfinite(zoneSize(:))) || any(zoneSize(:) <= 0) || ...
        ~isnumeric(surfaceHeight) || ~isscalar(surfaceHeight) || ~isfinite(surfaceHeight) || ...
        ~isnumeric(rimHeight) || ~isscalar(rimHeight) || ~isfinite(rimHeight) || rimHeight <= 0
    error('SimulationBridge:InvalidDestination', 'Bridge destination geometry contains invalid values.');
end
axisTransforms = {
    'DumeBallToX', '+Y', 90
    'DumeBallFromX', '+Y', -90
    'DumeBallToY', '+X', -90
    'DumeBallFromY', '+X', 90
    };
for k = 1:size(axisTransforms,1)
    addAxisTransform(model, axisTransforms{k,1}, axisTransforms{k,2}, axisTransforms{k,3}, [1500 80+80*k 1570 130+80*k]);
end
jointNames = {'DumeBallXJoint','DumeBallYJoint','DumeBallZJoint'};
for k = 1:numel(jointNames)
    add_block('sm_lib/Joints/Prismatic Joint', [model '/' jointNames{k}], 'Position', [1620 90+110*k 1680 140+110*k]);
end
frameConnections = {
    'World', 'DumeBallToX'
    'DumeBallToX', 'DumeBallXJoint'
    'DumeBallXJoint', 'DumeBallFromX'
    'DumeBallFromX', 'DumeBallToY'
    'DumeBallToY', 'DumeBallYJoint'
    'DumeBallYJoint', 'DumeBallFromY'
    'DumeBallFromY', 'DumeBallZJoint'
    };
for k = 1:size(frameConnections,1)
    connectFrameBlocks(model, frameConnections{k,1}, frameConnections{k,2});
end
add_block('sm_lib/Body Elements/Spherical Solid', [model '/DumePickPlaceBall'], 'Position', [1750 410 1820 480]);
set_param([model '/DumePickPlaceBall'], 'SphereRadius', sprintf('%.16g', radiusMeters), 'SphereRadiusUnits', 'm', 'GraphicDiffuseColor', '[0.9 0.18 0.08]');
connectBodyFrame(model, 'DumeBallZJoint', 'DumePickPlaceBall');

add_block('sm_lib/Frames and Transforms/Rigid Transform', [model '/DumeDestinationTransform'], 'Position', [1460 620 1530 680]);
trayCenter = guiPointToWorld([zoneCenter(:); surfaceHeight-rimHeight/2]);
set_param([model '/DumeDestinationTransform'], 'TranslationMethod', 'Cartesian', ...
    'TranslationCartesianOffset', sprintf('[%.16g %.16g %.16g]', trayCenter), 'TranslationCartesianOffsetUnits', 'm');
add_block('sm_lib/Body Elements/Brick Solid', [model '/DumeDestinationTray'], 'Position', [1620 620 1690 680]);
set_param([model '/DumeDestinationTray'], 'BrickDimensions', sprintf('[%.16g %.16g %.16g]', zoneSize(1)/1000, zoneSize(2)/1000, rimHeight/1000), ...
    'BrickDimensionsUnits', 'm', 'GraphicDiffuseColor', '[0.15 0.65 0.3]');
connectFrameBlocks(model, 'World', 'DumeDestinationTransform');
connectBodyFrame(model, 'DumeDestinationTransform', 'DumeDestinationTray');
set_param(model, 'SimulationCommand', 'update');
end

function addAxisTransform(model, name, axis, angle, position)
path = [model '/' name];
add_block('sm_lib/Frames and Transforms/Rigid Transform', path, 'Position', position);
set_param(path, 'RotationMethod', 'StandardAxis', 'RotationStandardAxis', axis, 'RotationAngle', sprintf('%.16g', angle), ...
    'RotationAngleUnits', 'deg', 'TranslationMethod', 'Cartesian', 'TranslationCartesianOffset', '[0 0 0]', 'TranslationCartesianOffsetUnits', 'm');
end

function connectFrameBlocks(model, sourceName, destinationName)
source = get_param([model '/' sourceName], 'PortHandles');
destination = get_param([model '/' destinationName], 'PortHandles');
add_line(model, source.RConn(1), destination.LConn(1), 'autorouting', 'on');
end

function connectBodyFrame(model, sourceName, destinationName)
source = get_param([model '/' sourceName], 'PortHandles');
destination = get_param([model '/' destinationName], 'PortHandles');
add_line(model, source.RConn(1), destination.RConn(1), 'autorouting', 'on');
end

function servoDeg = gripperClosureToServoDeg(closure, openDeg, closedDeg)
% Map GUI gripper closure (0=open, 1=closed) to v2 servo pivot degrees.
% The GUI closure comes from the Python/CAD-clearance model; the Simscape
% gripper is the real v2 linkage. Calibrate this LUT in Simscape for visual
% contact (especially during ball_phase=="gripper").
%
% Common GUI closures (from closure_for_ball_radius, approx):
%   radius 40mm -> 0.3579, 35mm -> 0.4706, 30mm -> 0.5803, 25mm -> 0.6886, 20mm -> 0.7968
% To calibrate: run sim_dume, command/pick a known ball radius, pause at the
% close waypoint, then tune servoDeg until CAD fingers touch the ball.
closure = min(max(double(closure), 0), 1);
lutClosure  = [0.0000 0.3579 0.4706 0.5803 0.6886 0.7968 1.0000];
% Default is linear (same as previous behavior). Replace with calibrated values.
lutServoDeg = [ ...
    openDeg + 0.0000 * (closedDeg - openDeg), ... % open
    openDeg + 0.3579 * (closedDeg - openDeg), ... % ~40mm ball
    openDeg + 0.4706 * (closedDeg - openDeg), ... % ~35mm ball
    openDeg + 0.5803 * (closedDeg - openDeg), ... % ~30mm ball
    openDeg + 0.6886 * (closedDeg - openDeg), ... % ~25mm ball
    openDeg + 0.7968 * (closedDeg - openDeg), ... % ~20mm ball
    openDeg + 1.0000 * (closedDeg - openDeg)];    % closed
servoDeg = interp1(lutClosure, lutServoDeg, closure, 'pchip', 'extrap');
servoDeg = min(max(servoDeg, min(openDeg, closedDeg)), max(openDeg, closedDeg));
end

function addGripperClosures(model, info)
if numel(info.loops) ~= 3
    error('Expected exactly three CAD closure definitions.');
end
closureNames = {info.loops.name};
blocks = get_param(model, 'Blocks');
present = cellfun(@(name) any(strcmp(blocks, name)), closureNames);
if all(present)
    return;
elseif any(present)
    error('The model contains only some of the CAD gripper closure joints.');
end
for k = 1:numel(info.loops)
    closure = info.loops(k);
    frames = {closure.frame_one, closure.frame_two};
    ext = zeros(1,2);
    for side = 1:2
        fr = frames{side};
        sub = [model '/' fr.link];
        tf = [sub '/ClosureTransform'];
        cp = [sub '/ClosurePort'];
        existing = get_param(sub, 'PortHandles');
        add_block('sm_lib/Frames and Transforms/Rigid Transform', tf, 'Position', [430 280 480 330]);
        set_param(tf, 'RotationMethod', 'RotationMatrix', 'RotationMatrix', mat2str(fr.rotation_matrix_in_link_frame, 16), ...
            'TranslationMethod', 'Cartesian', 'TranslationCartesianOffset', mat2str(fr.translation_m_in_link_frame, 16), ...
            'TranslationCartesianOffsetUnits', 'm');
        add_block([sub '/F'], cp, 'Position', [540 285 570 305]);
        set_param(cp, 'Port', '2', 'Side', 'Right');
        a = get_param([sub '/ReferenceFrame'], 'PortHandles');
        b = get_param(tf, 'PortHandles');
        c = get_param(cp, 'PortHandles');
        add_line(sub, a.RConn(1), b.LConn(1), 'autorouting', 'on');
        add_line(sub, b.RConn(1), c.RConn(1), 'autorouting', 'on');
        pports = get_param(sub, 'PortHandles');
        created = setdiff(pports.RConn, existing.RConn, 'stable');
        if numel(created) ~= 1
            error('Cannot uniquely identify the new closure port on %s.', sub);
        end
        ext(side) = created(1);
    end
    joint = [model '/' closure.name];
    add_block('sm_lib/Joints/Spherical Joint', joint, 'Position', [1000 120*k 1060 (120*k+45)]);
    jp = get_param(joint, 'PortHandles');
    add_line(model, ext(2), jp.LConn(1), 'autorouting', 'on');
    add_line(model, ext(1), jp.RConn(1), 'autorouting', 'on');
end
set_param(model, 'SimulationCommand', 'update');
end

function rebuildSourceModelCommand()
modelFolder = fileparts(mfilename('fullpath'));
rebuildSourceModel(modelFolder, fullfile(modelFolder, 'dum_e_simscape_generated.slx'));
end

function rebuildSourceModel(modelFolder, sourceModelFile)
name = 'dum_e_simscape_generated';
if bdIsLoaded(name)
    if ~strcmp(get_param(name, 'SimulationStatus'), 'stopped')
        error('Stop the existing %s simulation before rebuilding the model.', name);
    end
    close_system(name, 0);
end
if isfile(sourceModelFile)
    delete(sourceModelFile);
end
oldFolder = cd(modelFolder);
folderCleanup = onCleanup(@() cd(oldFolder)); %#ok<NASGU>
info = jsondecode(fileread(fullfile(modelFolder, 'loop_constraints.json')));
smimport(fullfile(modelFolder, 'dum_e_v2_mk16.urdf'), 'ModelName', name);
model = getfullname(name);
set_param([model '/MechanismConfiguration'], 'UniformGravity', 'Constant', ...
    'GravityVector', '[0 -9.80665 0]', 'GravityVectorUnits', 'm/s^2');
addGripperClosures(model, info);
Simulink.BlockDiagram.arrangeSystem(model);
save_system(model, sourceModelFile);
close_system(model, 0);
fprintf('Rebuilt clean source model: %s\n', sourceModelFile);
end

function tf = isCleanSourceModel(name, modelFile)
tf = false;
loadedHere = false;
if ~bdIsLoaded(name)
    try
        loadLiveModel(modelFile);
        loadedHere = true;
    catch
        return
    end
end
closeCleanup = onCleanup(@() closeLoadedModel(name, loadedHere)); %#ok<NASGU>
blocks = get_param(name, 'Blocks');
if any(~cellfun(@isempty, regexp(blocks, '^Dume|^dumeRadians_')))
    return
end
closures = {'cad_closure_rod_1_finger_1_joint','cad_closure_rod_2_finger_3_joint','cad_closure_rod_3_finger_2_joint'};
if ~all(cellfun(@(n) any(strcmp(blocks, n)), closures))
    return
end
gravity = get_param([name '/MechanismConfiguration'], 'GravityVector');
if ~strcmp(strtrim(gravity), '[0 -9.80665 0]')
    return
end
tf = true;
end

function closeLoadedModel(name, loadedHere)
if loadedHere && bdIsLoaded(name)
    close_system(name, 0);
end
end

function stopLiveSimulation(model)
if bdIsLoaded(model) && ~strcmp(get_param(model, 'SimulationStatus'), 'stopped')
    set_param(model, 'SimulationCommand', 'stop');
end
end

function loadLiveModel(modelFile)
warningState = warning('off', 'SystemBlock:MATLABSystem:SystemNameNotFound');
warningCleanup = onCleanup(@() warning(warningState)); %#ok<NASGU>
load_system(modelFile);
end
