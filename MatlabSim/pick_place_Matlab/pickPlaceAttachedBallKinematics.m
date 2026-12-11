function [ballPosition, ballVelocity, ballAcceleration] = ...
        pickPlaceAttachedBallKinematics(pose, velocity, acceleration)
% Return the grip-point motion in world XYZ for the local CAD-matched arm.
pose = pose(:);
velocity = velocity(:);
acceleration = acceleration(:);
if numel(pose) < 4 || numel(velocity) < 4 || numel(acceleration) < 4 || ...
        any(~isfinite(pose(1:4))) || any(~isfinite(velocity(1:4))) || ...
        any(~isfinite(acceleration(1:4)))
    error('PickPlaceBridge:InvalidPose', ...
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
rates = [shoulderRate, shoulderRate + elbowRate, ...
    shoulderRate + elbowRate + wristRate];
angularAccelerations = [shoulderAcceleration, ...
    shoulderAcceleration + elbowAcceleration, ...
    shoulderAcceleration + elbowAcceleration + wristAcceleration];

radial = sum(lengths .* cos(angles));
height = 0.150 + sum(lengths .* sin(angles));
radialRate = -sum(lengths .* sin(angles) .* rates);
heightRate = sum(lengths .* cos(angles) .* rates);
radialAcceleration = -sum(lengths .* ( ...
    cos(angles) .* rates.^2 + sin(angles) .* angularAccelerations));
heightAcceleration = sum(lengths .* ( ...
    -sin(angles) .* rates.^2 + cos(angles) .* angularAccelerations));

baseCos = cos(base);
baseSin = sin(base);
ballPosition = [radial * baseCos; radial * baseSin; height];
ballVelocity = [ ...
    radialRate * baseCos - radial * baseSin * baseRate; ...
    radialRate * baseSin + radial * baseCos * baseRate; ...
    heightRate];
ballAcceleration = [ ...
    (radialAcceleration - radial * baseRate^2) * baseCos - ...
        (2 * radialRate * baseRate + radial * baseAcceleration) * baseSin; ...
    (radialAcceleration - radial * baseRate^2) * baseSin + ...
        (2 * radialRate * baseRate + radial * baseAcceleration) * baseCos; ...
    heightAcceleration];
end
