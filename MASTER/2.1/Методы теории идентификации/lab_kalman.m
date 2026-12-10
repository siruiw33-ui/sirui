%% lab_kalman.m
% Домашнее задание №1. Оценка состояния линейным фильтром Калмана.
% MATLAB R2021b / Control System Toolbox.

clc; clear; close all;
rng(2021,'twister');

%% 1. Model and simulation parameters
A = [1.1269 -0.4940 0.1129; 1 0 0; 0 1 0];
B = [-0.3832; 0.5919; 0.5191];
C = [1 0 0]; D = 0;
T = 0.01; t = (0:T:10)'; N = numel(t);
u = sin(2*pi*0.2*t); x0 = zeros(3,1);
Q = 0.05*eye(3); R = 0.01;

% The assignment asks for two separate random() calls at every step:
% one for process noise and one for measurement noise.
processDist = makedist('Normal','mu',0,'sigma',sqrt(Q(1,1)));
measureDist = makedist('Normal','mu',0,'sigma',sqrt(R));

%% 2. Deterministic and noisy system
[X0,XQR,YQR] = simulatePlant(A,B,C,D,u,x0,N,processDist,measureDist);

%% 3. Nominal Kalman filter
% Re-fix the random sequence and regenerate the same noisy experiment,
% as required before applying the filter in item 3.1.
rng(2021,'twister');
[X0_filter,XQR_filter,YQR_filter] = simulatePlant(A,B,C,D,u,x0,N,processDist,measureDist);
assert(isequal(XQR,XQR_filter) && isequal(YQR,YQR_filter), ...
    'Noise replay failed: use the same rng seed for simulation and filtering.');
[X0,XQR,YQR] = deal(X0_filter,XQR_filter,YQR_filter);
[Xhat,traceP,eTrue,eNoisy]=runKalman(A,B,C,D,Q,R,u,YQR,X0,XQR,x0);
figure('Name','Kalman states');
for i=1:3
    subplot(3,1,i); plot(t,X0(i,:),'k','LineWidth',1.1); hold on;
    plot(t,XQR(i,:),'Color',[.85 .25 .15]); plot(t,Xhat(i,:),'b','LineWidth',1.1);
    grid on; ylabel(sprintf('x_%d',i));
    if i==1, title('Истинное, зашумленное и оцененное состояние'); end
    if i==3, xlabel('t, s'); end
    legend('без шума','с шумом','оценка','Location','best');
end
figure('Name','Kalman covariance and errors');
subplot(2,1,1); plot(t,traceP,'LineWidth',1.2); grid on;
xlabel('t, s'); ylabel('trace(P)'); title('След апостериорной ковариации');
subplot(2,1,2); bar([eTrue eNoisy]); grid on; xlabel('Состояние'); ylabel('Средняя |ошибка|');
legend('относительно X_0','относительно X_{QR}','Location','best');
fprintf('Nominal errors vs X0:  [%g %g %g]\n',eTrue);
fprintf('Nominal errors vs XQR: [%g %g %g]\n',eNoisy);

%% 3.4 Dual Kalman filter: state filter + parameter filter
% The course slides on recursive identification interpret the parameter
% vector as an additional state:
%   theta(k+1)=theta(k)+w_theta(k),
%   z_theta(k)=phi(k)'*theta(k)+v_theta(k).
% Here the first KF estimates x(k). The second KF estimates the unknown
% coefficients in the measurable transition equation
%   x1(k+1) = a11*x1(k)+a12*x2(k)+a13*x3(k)+b1*u(k).
% The shift rows of the companion-form model are kept known, as required by
% the given system structure. This is a practical dual/adaptive KF and is
% not the same as simply writing the prediction and correction steps twice.
theta0 = zeros(4,1); % deliberately no exact-model initialization
Ptheta0 = 100*eye(4);
Qtheta = 1e-6*eye(4);       % slow parameter variation
Rtheta = Q(1,1) + 0.05;     % uncertainty of the state-transition pseudo-measurement
[Xdual,tracePdual,thetaHat,tracePtheta] = runDualKalman( ...
    A,B,C,D,Q,R,u,YQR,X0,XQR,x0,theta0,Ptheta0,Qtheta,Rtheta);
edualTrue = mean(abs(X0-Xdual),2);
edualNoisy = mean(abs(XQR-Xdual),2);

figure('Name','Dual Kalman: state estimate');
for i=1:3
    subplot(3,1,i); plot(t,X0(i,:),'k','LineWidth',1.1); hold on;
    plot(t,XQR(i,:),'Color',[.85 .25 .15]); plot(t,Xdual(i,:),'m','LineWidth',1.1);
    grid on; ylabel(sprintf('x_%d',i));
    if i==1, title('Двойной фильтр: оценка состояния'); end
    if i==3, xlabel('t, s'); end
    legend('без шума','с шумом','двойной фильтр','Location','best');
end
figure('Name','Dual Kalman: parameter estimate');
names={'a_{11}','a_{12}','a_{13}','b_1'};
trueTheta=[A(1,:) B(1)]';
for i=1:4
    subplot(4,1,i); plot(t,thetaHat(i,:),'m','LineWidth',1.1); hold on;
    yline(trueTheta(i),'k--'); grid on; ylabel(names{i});
    if i==1, title('Параметрический Kalman-фильтр'); end
    if i==4, xlabel('t, s'); end
end
figure('Name','Dual Kalman: covariance and errors');
subplot(2,1,1); plot(t,tracePdual,'m',t,tracePtheta,'b--','LineWidth',1.1); grid on;
xlabel('t, s'); ylabel('trace(P)'); legend('state KF','parameter KF','Location','best');
subplot(2,1,2); bar([edualTrue edualNoisy]); grid on; xlabel('Состояние'); ylabel('Средняя |ошибка|');
legend('относительно X_0','относительно X_{QR}','Location','best');
fprintf('Dual KF errors vs X0:  [%g %g %g]\n',edualTrue);
fprintf('Dual KF errors vs XQR: [%g %g %g]\n',edualNoisy);
fprintf('Dual KF final theta [a11 a12 a13 b1]: [%g %g %g %g]\n',thetaHat(:,end));

%% 4. Inaccurate A, Q and R
cases={'A used by filter = 0.8A',.8*A,Q,R;
       'Q used by filter = 0.5I',A,.5*eye(3),R;
       'R used by filter = 0.1I',A,Q,.1};
summary=zeros(3,6);
figure('Name','Kalman sensitivity');
for j=1:3
    [xh,~,et,en]=runKalman(cases{j,2},B,C,D,cases{j,3},cases{j,4},u,YQR,X0,XQR,x0);
    summary(j,:)=[et(:)' en(:)']; subplot(3,1,j);
    plot(t,X0(1,:),'k'); hold on; plot(t,xh(1,:),'b'); grid on;
    ylabel('x_1'); title(cases{j,1}); if j==3, xlabel('t, s'); end
end
figure('Name','Kalman sensitivity errors'); bar(summary); grid on;
set(gca,'XTickLabel',{'0.8A','Q=0.5I','R=0.1I'}); xlabel('Сценарий'); ylabel('Средняя |ошибка|');
legend('x1 true','x2 true','x3 true','x1 noisy','x2 noisy','x3 noisy','Location','best');

% Full three-state plots analogous to the nominal experiment (items 4.1-4.3).
for j=1:3
    [xh,tp,et,en]=runKalman(cases{j,2},B,C,D,cases{j,3},cases{j,4},u,YQR,X0,XQR,x0);
    figure('Name',['Kalman ' cases{j,1}]);
    for i=1:3
        subplot(4,1,i); plot(t,X0(i,:),'k'); hold on; plot(t,XQR(i,:),'Color',[.85 .25 .15]); plot(t,xh(i,:),'b');
        grid on; ylabel(sprintf('x_%d',i)); if i==1, title(cases{j,1}); end
        legend('без шума','с шумом','оценка','Location','best');
    end
    subplot(4,1,4); plot(t,tp); grid on; xlabel('t, s'); ylabel('trace(P)');
end

% Save all figures generated by this script for the independent report.
figDir = fullfile(pwd,'figures_independent','kalman');
if ~exist(figDir,'dir'), mkdir(figDir); end
figs = findall(0,'Type','figure');
for ii=1:numel(figs)
    tag=regexprep(figs(ii).Name,'[^A-Za-z0-9]+','_');
    if isempty(tag), tag=sprintf('figure_%02d',ii); end
    exportgraphics(figs(ii),fullfile(figDir,[tag '.png']),'Resolution',180);
end

function [Xhat,traceP,errTrue,errNoisy]=runKalman(A,B,C,D,Q,R,u,y,X0,XQR,x0)
    N=numel(u); n=size(A,1); Xhat=zeros(n,N); traceP=zeros(1,N);
    xhat=x0; P=eye(n);
    for k=1:N
        if k==1, xpred=xhat; Ppred=P;
        else, xpred=A*xhat+B*u(k-1); Ppred=A*P*A'+Q; end
        S=C*Ppred*C'+R; K=(Ppred*C')/S;
        xhat=xpred+K*(y(k)-C*xpred-D*u(k)); P=(eye(n)-K*C)*Ppred;
        P=(P+P')/2; Xhat(:,k)=xhat; traceP(k)=trace(P);
    end
    errTrue=mean(abs(X0-Xhat),2); errNoisy=mean(abs(XQR-Xhat),2);
end

function [Xhat,traceP,thetaHat,tracePtheta]=runDualKalman(A,B,C,D,Q,R,u,y,X0,XQR,x0,theta0,Ptheta0,Qtheta,Rtheta)
    %#ok<INUSD>
    N=numel(u); n=size(A,1); Xhat=zeros(n,N); traceP=zeros(1,N);
    thetaHat=zeros(4,N); tracePtheta=zeros(1,N);
    xhat=x0; P=eye(n); theta=theta0; Ptheta=Ptheta0;
    thetaHat(:,1)=theta; tracePtheta(1)=trace(Ptheta);
    for k=1:N
        if k==1
            xpred=xhat; Ppred=P;
        else
            Ahat=A; Bhat=B; Ahat(1,:)=theta(1:3)'; Bhat(1)=theta(4);
            xpred=Ahat*xhat+Bhat*u(k-1); Ppred=Ahat*P*Ahat'+Q;
        end
        S=C*Ppred*C'+R; Kx=(Ppred*C')/S;
        xhat=xpred+Kx*(y(k)-C*xpred-D*u(k));
        P=(eye(n)-Kx*C)*Ppred; P=(P+P')/2;
        Xhat(:,k)=xhat; traceP(k)=trace(P);

        % Parameter KF update from the estimated state transition. The
        % current state estimate is used as a noisy pseudo-measurement.
        if k>=2
            phi=[Xhat(:,k-1);u(k-1)];
            thetaPred=theta; PthetaPred=Ptheta+Qtheta;
            Stheta=phi'*PthetaPred*phi+Rtheta;
            Ktheta=(PthetaPred*phi)/Stheta;
            ztheta=Xhat(1,k);
            theta=thetaPred+Ktheta*(ztheta-phi'*thetaPred);
            Ptheta=(eye(4)-Ktheta*phi')*PthetaPred;
            Ptheta=(Ptheta+Ptheta')/2;
        end
        thetaHat(:,k)=theta; tracePtheta(k)=trace(Ptheta);
    end
end

function [X0,XQR,YQR]=simulatePlant(A,B,C,D,u,x0,N,processDist,measureDist)
    n=size(A,1); X0=zeros(n,N); XQR=zeros(n,N); YQR=zeros(size(C,1),N);
    X0(:,1)=x0; XQR(:,1)=x0;
    % Measurement noise at the initial sample is generated separately.
    YQR(:,1)=C*XQR(:,1)+D*u(1)+random(measureDist,size(C,1),1);
    for k=1:N-1
        % First call: process noise omega(k).
        omega=random(processDist,n,1);
        X0(:,k+1)=A*X0(:,k)+B*u(k);
        XQR(:,k+1)=A*XQR(:,k)+B*u(k)+omega;
        % Second call: measurement noise nu(k+1).
        nu=random(measureDist,size(C,1),1);
        YQR(:,k+1)=C*XQR(:,k+1)+D*u(k+1)+nu;
    end
end
