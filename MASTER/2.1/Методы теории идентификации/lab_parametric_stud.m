%% Laboratory 3: polynomial parametric identification (R2021b)
% Four experiments follow the assignment literally. System Identification
% App is not launched; the bonus code workflow performs the same polynomial
% model estimations with arx/armax/bj/oe.
clc; clear; close all; rng(2026,'twister');

%% 1. Plant, filter, sample grid
T=0.01; t=(0:T:10)'; N=numel(t); w0=2*pi*10; xi=0.2; Kf=10;
s=tf('s'); Gs=w0^2/(s^2+2*w0*xi*s+w0^2); Hs=Kf/(s+1);
Gd=c2d(Gs,T,'foh'); Hd=c2d(Hs,T,'foh'); Wd=[Gd Hd];
pd=makedist('Normal','mu',0,'sigma',1);
u1=random(pd,N,1); u2=lsim(Hd,u1,t);
% Assignment-specified second input columns (noise-source signals).
u3=[u2,0.1*u1]; u4=[u1,0.1*u1];
y1=lsim(Gd,u1,t); y2=lsim(Gd,u2,t);
y3=lsim(Wd,u3,t); y4=lsim(Wd,u4,t);

%% 2. Dataset definitions: noise source is not an external control input
D={iddata(y1,u1,T), iddata(y2,u2,T), iddata(y3,u2,T), iddata(y4,u1,T)};
dataNames={'D1 white input, no measurement noise'; ...
           'D2 filtered input, no measurement noise'; ...
           'D3 filtered input with weakly correlated measurement noise'; ...
           'D4 white input with strongly correlated measurement noise'};

%% 3. Prior structural/order analysis (FOH model)
% FOH discrete plant: A has 2nd order, B has 3 coefficients, nk=0.
% H has numerator and denominator of first order.
order.ARX=[2 3 0];             % [na nb nk]
order.ARMAX=[2 3 2 0];         % [na nb nc nk], approximate shared A noise model
order.BJ=[3 1 1 2 0];          % [nb nc nd nf nk], separates plant/noise channels
order.OE=[3 2 0];              % [nb nf nk], no explicit colored-noise model
modelNames={'ARX','ARMAX','BJ','OE'};
fitTypes={'arx','armax','bj','oe'};
orderList={order.ARX,order.ARMAX,order.BJ,order.OE};

%% 4. Estimate four structures for each dataset
models=cell(4,4); fitPct=nan(4,4); coeff=cell(4,4);
for d=1:4
    fprintf('\n%s\n',dataNames{d});
    for m=1:4
        switch fitTypes{m}
            case 'arx',   models{d,m}=arx(D{d},orderList{m});
            case 'armax', models{d,m}=armax(D{d},orderList{m});
            case 'bj',    models{d,m}=bj(D{d},orderList{m});
            case 'oe',    models{d,m}=oe(D{d},orderList{m});
        end
        yh=sim(models{d,m},D{d}); y=D{d}.OutputData;
        fitPct(d,m)=100*(1-norm(y-yh.OutputData)/norm(y-mean(y)));
        coeff{d,m}=getPolynomials(models{d,m},m);
        fprintf('%s orders=%s, fit=%.4f%%\n',modelNames{m},mat2str(orderList{m}),fitPct(d,m));
    end
end

%% 5. Model Output plots: exactly four model curves per dataset
figDir=fullfile(pwd,'figures_independent','parametric');
if ~exist(figDir,'dir'), mkdir(figDir); end
for d=1:4
    f=figure('Name',sprintf('L3_ModelOutput_D%d',d),'Color','w'); hold on;
    for m=1:4
        yh=sim(models{d,m},D{d});
        plot(t,yh.OutputData,'LineWidth',1.0,'DisplayName',modelNames{m});
    end
    grid on; xlabel('t, s'); ylabel('Model output'); title(dataNames{d});
    legend('Location','best');
    exportgraphics(f,fullfile(figDir,sprintf('L3_ModelOutput_D%d.png',d)),'Resolution',180);
end

%% 6. Fit summary and polynomial coefficient export
fitTable=array2table(fitPct,'VariableNames',modelNames,'RowNames',{'D1','D2','D3','D4'});
disp('Model-output fit on assignment datasets, percent:'); disp(fitTable);
[numG,denG]=tfdata(Gd,'v'); [numH,denH]=tfdata(Hd,'v');
S=struct(); S.order=orderList; S.modelNames=modelNames; S.dataNames=dataNames;
S.fitPct=fitPct; S.coeff=coeff; S.trueGnum=numG; S.trueGden=denG;
S.trueHnum=numH; S.trueHden=denH; S.T=T; S.w0=w0; S.xi=xi; S.Kf=Kf;
S.rhoD3=corr(u2,u3(:,2)); S.rhoD4=corr(u1,u4(:,2));
S.We3dc=dcgain(Gd+0.1); S.We4dc=dcgain(Gd+0.1*Hd);
fid=fopen(fullfile(figDir,'lab3_assignment_results.json'),'w','n','UTF-8');
fprintf(fid,'%s',jsonencode(S)); fclose(fid);
fid=fopen(fullfile(figDir,'lab3_assignment_results.csv'),'w','n','UTF-8');
fprintf(fid,'Dataset,Structure,Orders,FitPercent,A,B,C,D,F\n');
for d=1:4
    for m=1:4
        c=coeff{d,m};
        fprintf(fid,'D%d,%s,"%s","%s","%s","%s","%s","%s",%.6f\n', ...
            d,modelNames{m},mat2str(orderList{m}),c.A,c.B,c.C,c.D,c.F,fitPct(d,m));
    end
end
fclose(fid);
fprintf('\nOrders used: ARX %s; ARMAX %s; BJ %s; OE %s\n', ...
    mat2str(order.ARX),mat2str(order.ARMAX),mat2str(order.BJ),mat2str(order.OE));
fprintf('True Gd numerator=%s denominator=%s\n',mat2str(numG,6),mat2str(denG,6));
fprintf('True Hd numerator=%s denominator=%s\n',mat2str(numH,6),mat2str(denH,6));
fprintf('Sample correlations: D3 %.4f, D4 %.4f; equivalent DC gains We3 %.4f, We4 %.4f\n', ...
    S.rhoD3,S.rhoD4,S.We3dc,S.We4dc);
% Save the assignment data and exact-model reference for reporting/reproduction.
save(fullfile(figDir,'lab3_assignment_data.mat'),'t','T','u1','u2','u3','u4', ...
    'y1','y2','y3','y4','Gd','Hd','Wd','models','order','fitPct','coeff');
fprintf('Lab 3 assignment-compliant script completed.\n');

function c=getPolynomials(mdl,structureIndex)
    % Only report polynomials that belong to each model structure.
    empty='—'; c=struct('A',empty,'B',empty,'C',empty,'D',empty,'F',empty);
    switch structureIndex
        case 1, names={'A','B'};       % ARX: A y = B u + e
        case 2, names={'A','B','C'};   % ARMAX: A y = B u + C e
        case 3, names={'B','C','D','F'}; % BJ: y = B/F u + C/D e
        case 4, names={'B','F'};       % OE: y = B/F u + e
    end
    for k=1:numel(names)
        name=names{k}; v=mdl.(name); if iscell(v), v=v{1}; end
        c.(name)=mat2str(v,6);
    end
end
