%% lab_nonparametric_stud.m
% Лабораторная работа №2. Непараметрическая идентификация.
% MATLAB R2021b / System Identification Toolbox.

clc; clear; close all; rng(2021,'twister');

%% 1. Plant, filter and signals
% omega0 is specified as 10 Hz in the task; transfer functions use rad/s.
omega0=2*pi*10; xi=.2; K=10; T=.01; t=(0:T:10)'; N=numel(t); Fs=1/T;
s=tf('s'); Gs=omega0^2/(s^2+2*omega0*xi*s+omega0^2); Hs=K/(s+1);
Gd=c2d(Gs,T,'foh'); Hd=c2d(Hs,T,'foh'); Wd=[Gd Hd];
u1=random(makedist('Normal','mu',0,'sigma',1),N,1); u2=lsim(Hd,u1,t);
u3=[u2 .1*u1]; u4=[u1 .1*u1];
y1=lsim(Gd,u1,t); y2=lsim(Gd,u2,t); y3=lsim(Wd,u3,t); y4=lsim(Wd,u4,t);
rhoD3=corr(u2,u3(:,2));   % weak correlation between input and noise source
rhoD4=corr(u1,u4(:,2));   % strong correlation between input and noise source
freqHz=logspace(-2,2,500)'; w=2*pi*freqHz;
% Keep the requested full grid, but only estimate below Nyquist (50 Hz).
wEst=w(w < pi/T);

%% 2. Spectra and preliminary analysis
[f,Su1]=localSpectrum(u1,Fs); [~,Su2]=localSpectrum(u2,Fs);
[~,Sy1]=localSpectrum(y1,Fs); [~,Sy2]=localSpectrum(y2,Fs);
figure('Name','Lab 2 preliminary lab_plot1');
lab_plot1(t,u1,u2,y1,y2,f,Su1,Su2,Sy1,Sy2);

%% 3. D1 and D2: SPA, SPAFRD and ETFE
D1=iddata(y1,u1,T); D2=iddata(y2,u2,T);
gA1=spa(D1,[],wEst); gA2=spafdr(D1,[],wEst); gA3=etfe(D1);
gB1=spa(D2,[],wEst); gB2=spafdr(D2,[],wEst); gB3=etfe(D2);
figure('Name','Lab 2 input informativeness lab_plot2');
subplot(1,2,1); lab_plot2(Gd,gA1,gA2,gA3,w,{'SPA','SPAFDR','ETFE','True'},[0.01 45]); title('D1: белый шум');
subplot(1,2,2); lab_plot2(Gd,gB1,gB2,gB3,w,{'SPA','SPAFDR','ETFE','True'},[0.01 45]); title('D2: фильтрованный шум');

%% 4. Measurement noise: D3 and D4
D3=iddata(y3,u3,T); D4=iddata(y4,u4,T);
gC1=spa(D3,[],wEst); gC2=spafdr(D3,[],wEst); gC3=etfe(D3);
gD1=spa(D4,[],wEst); gD2=spafdr(D4,[],wEst); gD3=etfe(D4);
figure('Name','Lab 2 measurement noise lab_plot2');
subplot(2,2,1); lab_plot2(Gd,gC1(1),gC2(1),gC3(1),w,{'SPA G','SPAFDR G','ETFE G','True G'},[0.01 45]); title('D3: G, rho=0');
subplot(2,2,2); lab_plot2(Hd,gC1(2),gC2(2),gC3(2),w,{'SPA H','SPAFDR H','ETFE H','True H'},[0.01 45]); title('D3: H, rho=0');
subplot(2,2,3); lab_plot2(Gd,gD1(1),gD2(1),gD3(1),w,{'SPA G','SPAFDR G','ETFE G','True G'},[0.01 45]); title('D4: G, rho=1');
subplot(2,2,4); lab_plot2(Hd,gD1(2),gD2(2),gD3(2),w,{'SPA H','SPAFDR H','ETFE H','True H'},[0.01 45]); title('D4: H, rho=1');

%% 5. Parameters of SPA and SPAFRD
wSize=[10 50 100]; Resol=[10 50 100]; spaEst=cell(1,3); spafdrEst=cell(1,3);
for i=1:3, spaEst{i}=spa(D2,wSize(i),wEst); spafdrEst{i}=spafdr(D2,Resol(i),wEst); end
figure('Name','Lab 2 method parameters lab_plot2');
subplot(1,2,1); lab_plot2(Gd,spaEst{1},spaEst{2},spaEst{3},w,{'wSize=10','wSize=50','wSize=100','True'},[0.01 45]); title('SPA');
subplot(1,2,2); lab_plot2(Gd,spafdrEst{1},spafdrEst{2},spafdrEst{3},w,{'Resol=10','Resol=50','Resol=100','True'},[0.01 45]); title('SPAFRD');

% Task 6.3 says H(e^jw) but names D2={y2,u2}, which only identifies G.
% Add a valid shaping-filter dataset D_H={u2,u1}, since u2=H(q)u1.
DH=iddata(u2,u1,T); hResol=cell(1,3);
for i=1:3, hResol{i}=spafdr(DH,Resol(i),wEst); end
figure('Name','Lab 2 H filter SPAFDR parameter check lab_plot2');
lab_plot2(Hd,hResol{1},hResol{2},hResol{3},w, ...
    {'Resol=10','Resol=50','Resol=100','True H'},[0.01 45]);
title('Дополнительная оценка H по D_H={u_2,u_1}');

% Phase plots use the same lab_plot2 interface with the 'phase' option.
figure('Name','Lab 2 phase comparison lab_plot2');
subplot(1,2,1); lab_plot2(Gd,gA1,gA2,gA3,w,{'SPA','SPAFDR','ETFE','True'},[0.01 45],'phase'); title('D1 phase');
subplot(1,2,2); lab_plot2(Gd,gB1,gB2,gB3,w,{'SPA','SPAFDR','ETFE','True'},[0.01 45],'phase'); title('D2 phase');

%% 5.1 Quantitative comparison tables for the report
wBand=wEst(wEst>=2*pi*1 & wEst<=2*pi*40);
metrics=struct();
metrics.rho3=rhoD3; metrics.rho4=rhoD4;
metrics.D3G=[rmsMagErrorDb(gC1(1),Gd,wBand), rmsMagErrorDb(gC2(1),Gd,wBand), rmsMagErrorDb(gC3(1),Gd,wBand)];
metrics.D3H=[rmsMagErrorDb(gC1(2),Hd,wBand), rmsMagErrorDb(gC2(2),Hd,wBand), rmsMagErrorDb(gC3(2),Hd,wBand)];
metrics.D4G=[rmsMagErrorDb(gD1(1),Gd,wBand), rmsMagErrorDb(gD2(1),Gd,wBand), rmsMagErrorDb(gD3(1),Gd,wBand)];
metrics.D4H=[rmsMagErrorDb(gD1(2),Hd,wBand), rmsMagErrorDb(gD2(2),Hd,wBand), rmsMagErrorDb(gD3(2),Hd,wBand)];
[metrics.peakSPA,metrics.peakHzSPA]=peakMagDb(spaEst{1},w);
[metrics.peakSPAFDR,metrics.peakHzSPAFDR]=peakMagDb(spafdrEst{1},w);
[metrics.peakTrue,metrics.peakHzTrue]=peakMagDb(Gd,w);
for i=1:3
    peakSPA(i)=peakMagDb(spaEst{i},w); %#ok<SAGROW>
    peakSPAFDR(i)=peakMagDb(spafdrEst{i},w); %#ok<SAGROW>
    rmsSPA(i)=rmsMagErrorDb(spaEst{i},Gd,wBand); %#ok<SAGROW>
    rmsSPAFDR(i)=rmsMagErrorDb(spafdrEst{i},Gd,wBand); %#ok<SAGROW>
end
metrics.peakSPAall=peakSPA; metrics.peakSPAFDRall=peakSPAFDR;
metrics.rmsSPAall=rmsSPA; metrics.rmsSPAFDRall=rmsSPAFDR;
metrics.HResolRMS=[rmsMagErrorDb(hResol{1},Hd,wBand), ...
    rmsMagErrorDb(hResol{2},Hd,wBand), rmsMagErrorDb(hResol{3},Hd,wBand)];
metrics.shortD1=[rmsMagErrorDb(gA1,Gd,wBand), rmsMagErrorDb(gA2,Gd,wBand), rmsMagErrorDb(gA3,Gd,wBand)];
metrics.shortD2=[rmsMagErrorDb(gB1,Gd,wBand), rmsMagErrorDb(gB2,Gd,wBand), rmsMagErrorDb(gB3,Gd,wBand)];

%% 6. Task 7: repeat the experiments with 1000 seconds of data
runLongExperiment=true;
if runLongExperiment
    tLong=(0:T:1000)'; uLong=random(makedist('Normal','mu',0,'sigma',1),numel(tLong),1);
    eLong=random(makedist('Normal','mu',0,'sigma',1),numel(tLong),1);
    u2Long=lsim(Hd,uLong,tLong);
    u3Long=[u2Long .1*uLong]; u4Long=[uLong .1*uLong];
    y1Long=lsim(Gd,uLong,tLong); y2Long=lsim(Gd,u2Long,tLong);
    y3Long=lsim(Wd,u3Long,tLong); y4Long=lsim(Wd,u4Long,tLong);
    D1Long=iddata(y1Long,uLong,T); D2Long=iddata(y2Long,u2Long,T);
    D3Long=iddata(y3Long,u3Long,T); D4Long=iddata(y4Long,u4Long,T);
    longData={D1Long,D2Long,D3Long,D4Long}; longEst=cell(4,3);
    for d=1:4
        longEst{d,1}=spa(longData{d},[],wEst);
        longEst{d,2}=spafdr(longData{d},[],wEst);
        longEst{d,3}=etfe(longData{d});
    end
    figure('Name','Lab 2 1000-second magnitude comparison lab_plot2');
    subplot(2,2,1); lab_plot2(Gd,longEst{1,1},longEst{1,2},longEst{1,3},w,{'SPA','SPAFDR','ETFE','True'},[0.01 45]); title('D1, 1000 s');
    subplot(2,2,2); lab_plot2(Gd,longEst{2,1},longEst{2,2},longEst{2,3},w,{'SPA','SPAFDR','ETFE','True'},[0.01 45]); title('D2, 1000 s');
    subplot(2,2,3); lab_plot2(Gd,longEst{3,1}(1),longEst{3,2}(1),longEst{3,3}(1),w,{'SPA','SPAFDR','ETFE','True'},[0.01 45]); title('D3: G, 1000 s');
    subplot(2,2,4); lab_plot2(Gd,longEst{4,1}(1),longEst{4,2}(1),longEst{4,3}(1),w,{'SPA','SPAFDR','ETFE','True'},[0.01 45]); title('D4: G, 1000 s');
    figure('Name','Lab 2 1000-second noise-channel comparison lab_plot2');
    subplot(2,2,1); lab_plot2(Gd,longEst{3,1}(1),longEst{3,2}(1),longEst{3,3}(1),w,{'SPA','SPAFDR','ETFE','True G'},[0.01 45]); title('D3: G, 1000 s');
    subplot(2,2,2); lab_plot2(Hd,longEst{3,1}(2),longEst{3,2}(2),longEst{3,3}(2),w,{'SPA','SPAFDR','ETFE','True H'},[0.01 45]); title('D3: H, 1000 s');
    subplot(2,2,3); lab_plot2(Gd,longEst{4,1}(1),longEst{4,2}(1),longEst{4,3}(1),w,{'SPA','SPAFDR','ETFE','True G'},[0.01 45]); title('D4: G, 1000 s');
    subplot(2,2,4); lab_plot2(Hd,longEst{4,1}(2),longEst{4,2}(2),longEst{4,3}(2),w,{'SPA','SPAFDR','ETFE','True H'},[0.01 45]); title('D4: H, 1000 s');
    metrics.longD1=[rmsMagErrorDb(longEst{1,1},Gd,wBand), rmsMagErrorDb(longEst{1,2},Gd,wBand), rmsMagErrorDb(longEst{1,3},Gd,wBand)];
    metrics.longD2=[rmsMagErrorDb(longEst{2,1},Gd,wBand), rmsMagErrorDb(longEst{2,2},Gd,wBand), rmsMagErrorDb(longEst{2,3},Gd,wBand)];
    metrics.longD3G=[rmsMagErrorDb(longEst{3,1}(1),Gd,wBand),rmsMagErrorDb(longEst{3,2}(1),Gd,wBand),rmsMagErrorDb(longEst{3,3}(1),Gd,wBand)];
    metrics.longD3H=[rmsMagErrorDb(longEst{3,1}(2),Hd,wBand),rmsMagErrorDb(longEst{3,2}(2),Hd,wBand),rmsMagErrorDb(longEst{3,3}(2),Hd,wBand)];
    metrics.longD4G=[rmsMagErrorDb(longEst{4,1}(1),Gd,wBand),rmsMagErrorDb(longEst{4,2}(1),Gd,wBand),rmsMagErrorDb(longEst{4,3}(1),Gd,wBand)];
    metrics.longD4H=[rmsMagErrorDb(longEst{4,1}(2),Hd,wBand),rmsMagErrorDb(longEst{4,2}(2),Hd,wBand),rmsMagErrorDb(longEst{4,3}(2),Hd,wBand)];
    figDir = fullfile(pwd,'figures_independent','nonparametric');
    if ~exist(figDir,'dir'), mkdir(figDir); end
    save(fullfile(figDir,'long_results.mat'), ...
        'tLong','uLong','u2Long','u3Long','u4Long','y1Long','y2Long','y3Long','y4Long','longEst');
    fid=fopen(fullfile(figDir,'lab2_metrics.json'),'w','n','UTF-8');
    fprintf(fid,'%s',jsonencode(metrics)); fclose(fid);
    disp(metrics);
end
fprintf('Lab 2 completed. D1-D4 and all estimates are in the workspace.\n');

figDir = fullfile(pwd,'figures_independent','nonparametric');
if ~exist(figDir,'dir'), mkdir(figDir); end
figs = findall(0,'Type','figure');
for ii=1:numel(figs)
    tag=regexprep(figs(ii).Name,'[^A-Za-z0-9]+','_');
    if isempty(tag), tag=sprintf('figure_%02d',ii); end
    exportgraphics(figs(ii),fullfile(figDir,[tag '.png']),'Resolution',180);
end

function [f,S]=localSpectrum(x,Fs)
    x=x(:)-mean(x(:)); n=numel(x); z=fft(x.*tukeywin(n,.05)); m=floor(n/2)+1;
    S=abs(z(1:m))/n; if m>2, S(2:end-1)=2*S(2:end-1); end; f=(0:m-1)'*Fs/n;
end

function localBodeCompare(systems,w,labels)
    colors=lines(numel(systems)); hold on;
    wPlot=w(w<=2*pi*45); % Report only the physically identifiable band (< Nyquist).
    for k=1:numel(systems)
        try, [mag,~,ww]=bode(systems{k},wPlot); catch, [mag,~,ww]=bode(systems{k}); end
        semilogx(squeeze(ww)/(2*pi),20*log10(max(abs(squeeze(mag)),eps)),'LineWidth',1.1,'Color',colors(k,:));
    end
    grid on; xlim([0.01 45]); xlabel('f, Hz'); ylabel('Magnitude, dB'); legend(labels,'Location','best');
end

function localPhaseCompare(systems,w,labels)
    colors=lines(numel(systems)); hold on; wPlot=w(w<=2*pi*45);
    for k=1:numel(systems)
        try, [~,phase,ww]=bode(systems{k},wPlot); catch, [~,phase,ww]=bode(systems{k}); end
        semilogx(squeeze(ww)/(2*pi),squeeze(phase),'LineWidth',1.1,'Color',colors(k,:));
    end
    grid on; xlim([0.01 45]); xlabel('f, Hz'); ylabel('Phase, deg'); legend(labels,'Location','best');
end

function lab_plot1(t,u1,u2,y1,y2,f,Su1,Su2,Sy1,Sy2)
    subplot(2,2,1); plot(t,u1); hold on; plot(t,u2); hold off;
    grid on; grid minor; xlabel('Time, [s]'); title('Входное воздействие'); legend({'u_1','u_2'},'Location','NorthEast');
    subplot(2,2,3); plot(t,y1); hold on; plot(t,y2); hold off;
    grid on; grid minor; xlabel('Time, [s]'); title('Выход системы'); legend({'y_1','y_2'},'Location','NorthEast');
    subplot(2,2,2); semilogx(max(f,eps),mag2db(max(Su1,eps))); hold on; semilogx(max(f,eps),mag2db(max(Su2,eps))); hold off;
    grid on; grid minor; xlabel('Frequency, [Hz]'); title('Спектры входных сигналов'); legend({'S(u_1)','S(u_2)'},'Location','NorthEast');
    subplot(2,2,4); semilogx(max(f,eps),mag2db(max(Sy1,eps))); hold on; semilogx(max(f,eps),mag2db(max(Sy2,eps))); hold off;
    grid on; grid minor; xlabel('Frequency, [Hz]'); title('Спектры выходных сигналов'); legend({'S(y_1)','S(y_2)'},'Location','NorthEast');
end

function lab_plot2(trueSys,g1,g2,g3,w,lgnd,limx,mode)
    if nargin < 8, mode='mag'; end
    systems={g1,g2,g3,trueSys}; colors=lines(4); hold on;
    for k=1:4
        try, [mag,phase,ww]=bode(systems{k},w); catch, [mag,phase,ww]=bode(systems{k}); end
        ww=squeeze(ww);
        if strcmpi(mode,'phase')
            val=squeeze(phase);
            semilogx(ww/(2*pi),val,'LineWidth',1.2,'Color',colors(k,:));
        else
            val=mag2db(abs(squeeze(mag)));
            semilogx(ww/(2*pi),val,'LineWidth',1.2,'Color',colors(k,:));
        end
    end
    grid on; grid minor; xlim(limx); xlabel('f, Hz');
    if strcmpi(mode,'phase'), ylabel('\phi, deg'); else, ylabel('|W|, dB'); end
    legend(lgnd,'Location','best');
end

function e=rmsMagErrorDb(est,tru,wBand)
    [magE,~,wE]=bode(est,wBand); [magT,~,wT]=bode(tru,wBand);
    eE=mag2db(max(abs(squeeze(magE)),eps)); eT=mag2db(max(abs(squeeze(magT)),eps));
    if numel(wE)~=numel(wT)
        eT=interp1(wT(:)/(2*pi),eT(:),wE(:)/(2*pi),'linear','extrap');
    end
    e=sqrt(mean((eE(:)-eT(:)).^2));
end

function [peakDb,peakHz]=peakMagDb(sys,w)
    band=w(w>=2*pi*8 & w<=2*pi*12);
    [mag,~,ww]=bode(sys,band); md=mag2db(abs(squeeze(mag))); [mx,ix]=max(md(:));
    peakDb=mx; peakHz=ww(ix)/(2*pi);
end
