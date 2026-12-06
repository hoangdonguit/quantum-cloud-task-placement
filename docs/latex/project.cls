% NT409 course-project layout adapted from the public SVUIT-MMTT project template.
% That template descends from HCMUIT_thesistemplate by Son Nguyen-Hong.
% See README.md and LICENSE-template.txt for the original sources.
\NeedsTeXFormat{LaTeX2e}
\ProvidesClass{project}[2026/12/05 UIT NT409 course project report]
\LoadClass[a4paper,12pt,oneside,openany]{memoir}
\RequirePackage{fontspec}
\RequirePackage{geometry,graphicx,indentfirst,setspace,needspace}
\RequirePackage{tikz}
\RequirePackage[table]{xcolor}
\RequirePackage{amsmath}
\RequirePackage{unicode-math}
\RequirePackage{array,longtable,booktabs}
\RequirePackage{xurl}
\RequirePackage[unicode,pdfencoding=auto]{hyperref}
\usetikzlibrary{calc}

\IfFontExistsTF{Times New Roman}{\setmainfont{Times New Roman}}{%
  \IfFontExistsTF{Liberation Serif}{\setmainfont{Liberation Serif}}%
    {\setmainfont{TeX Gyre Termes}}}
\setmathfont{Latin Modern Math}
\geometry{a4paper,left=3cm,right=2cm,top=2.22cm,bottom=2.15cm,footskip=1.1cm}
\definecolor{ReportNavy}{HTML}{17365D}
\definecolor{ReportLight}{HTML}{E8EFF7}
\definecolor{ReportStripe}{HTML}{F6F8FA}
\definecolor{ReportRule}{HTML}{AEBED0}
\hypersetup{colorlinks=true,linkcolor=ReportNavy,citecolor=ReportNavy,urlcolor=ReportNavy,linktoc=all}
\setlength{\parindent}{0.75cm}
\setlength{\parskip}{4pt plus .3pt}
\setlength{\emergencystretch}{2em}
\setlength{\tabcolsep}{3.8pt}
\setlength{\LTpre}{4pt}
\setlength{\LTpost}{5pt}
\setlength{\LTleft}{\fill}
\setlength{\LTright}{\fill}
\setlength{\LTcapwidth}{.995\textwidth}
\renewcommand{\arraystretch}{1.08}
\raggedbottom
\frenchspacing
\AtBeginDocument{\setSpacing{1.12}\fontsize{13}{14.9}\selectfont}
\newcommand{\ReportCellFont}{\fontsize{13}{14.4}\selectfont}
\newcommand{\ReportFrontFont}{\setSpacing{1}\fontsize{13}{15.6}\selectfont}
\newcommand{\reporttablehead}[1]{\centering\arraybackslash\textbf{#1}}
\renewcommand{\tablename}{Bảng}
\renewcommand{\figurename}{Hình}
\renewcommand{\contentsname}{MỤC LỤC}
\renewcommand{\listtablename}{DANH MỤC BẢNG}
\renewcommand{\listfigurename}{DANH MỤC HÌNH}
\captiondelim{. }
\captionnamefont{\bfseries\color{ReportNavy}}
\captiontitlefont{\bfseries\color{ReportNavy}}
\captionstyle[\raggedright]{\raggedright}
\setlength{\abovecaptionskip}{4pt}
\setlength{\belowcaptionskip}{4pt}
\counterwithout{table}{chapter}
\counterwithout{figure}{chapter}
\counterwithout{equation}{chapter}
\setcounter{tocdepth}{2}
\setsecheadstyle{\fontsize{13}{15}\selectfont\bfseries\color{ReportNavy}}
\setsubsecheadstyle{\fontsize{13}{15}\selectfont\bfseries\color{ReportNavy}}
\setbeforesecskip{-12pt plus -2pt}
\setaftersecskip{5pt}
\setbeforesubsecskip{-8pt plus -2pt}
\setaftersubsecskip{3pt}
\setlength{\cftbeforesectionskip}{0pt}
\setlength{\cftbeforesubsectionskip}{0pt}
\setlength{\cftsubsectionindent}{.45cm}
\setlength{\cftsectionindent}{0pt}
\setlength{\cfttablenumwidth}{4.0em}
\setlength{\cftfigurenumwidth}{4.0em}
\renewcommand{\cfttablepresnum}{Bảng }
\renewcommand{\cftfigurepresnum}{Hình }
\renewcommand{\cfttableaftersnum}{.}
\renewcommand{\cftfigureaftersnum}{.}
\renewcommand{\cftsectionleader}{\cftdotfill{\cftdotsep}}
\renewcommand{\cftsubsectionleader}{\cftdotfill{\cftdotsep}}
\renewcommand{\cftsectionfont}{\normalfont}
\renewcommand{\cftsubsectionfont}{\normalfont}
\renewcommand{\cftsectionpagefont}{\normalfont}
\renewcommand{\cftsubsectionpagefont}{\normalfont}
\makepagestyle{report}
\makeoddfoot{report}{}{\thepage}{}
\pagestyle{report}

\newcommand{\reportmainsection}[1]{%
  \Needspace{5\baselineskip}\phantomsection%
  \section*{#1}\addcontentsline{toc}{section}{#1}}
\newcommand{\reportsubsection}[1]{%
  \Needspace{4\baselineskip}\phantomsection%
  \subsection*{#1}\addcontentsline{toc}{subsection}{#1}}
\newcommand{\reportlabel}[1]{\Needspace{3\baselineskip}\par\noindent
    \textcolor{ReportNavy}{\bfseries #1}\par\nobreak}
\newcommand{\reportdirectory}[2]{%
  \par\noindent\hbox to \linewidth{\hfil\textcolor{ReportNavy}{\bfseries #1}\hfil}%
  \par\vspace{8pt}\@starttoc{#2}\par}

\newcommand{\upperuniname}[1]{\def\@upperuniname{#1}}
\newcommand{\uniname}[1]{\def\@uniname{#1}}
\newcommand{\deptname}[1]{\def\@deptname{#1}}
\newcommand{\reporttype}[1]{\def\@reporttype{#1}}
\newcommand{\coursetitle}[1]{\def\@coursetitle{#1}}
\newcommand{\titlelines}[2]{\def\@titlefirst{#1}\def\@titlesecond{#2}}
\newcommand{\supervisorname}[1]{\def\@supervisorname{#1}}
\newcommand{\students}[1]{\def\@students{#1}}
\newcommand{\projectrepo}[1]{\def\@projectrepo{#1}}
\newcommand{\reporttime}[1]{\def\@reporttime{#1}}
\newcommand{\coverpage}{%
  \thispagestyle{empty}%
  \begin{tikzpicture}[remember picture,overlay]
    \draw[ReportNavy,line width=.9pt]
      ($(current page.north west)+(1.02cm,-1.02cm)$)
      rectangle ($(current page.south east)+(-1.02cm,1.02cm)$);
    \draw[ReportNavy,line width=.43pt]
      ($(current page.north west)+(1.14cm,-1.14cm)$)
      rectangle ($(current page.south east)+(-1.14cm,1.14cm)$);
  \end{tikzpicture}%
  \vspace*{14pt}\begingroup\setlength{\parskip}{0pt}%
  \noindent\begin{minipage}{15cm}
  \begin{center}
    {\bfseries\@upperuniname\par\vspace{4pt}
    \@uniname\par\vspace{4pt}
    \@deptname\par}\vspace{17pt}
    \includegraphics[width=3.85cm]{graphics/uit.png}\par\vspace{16pt}
    {\fontsize{16}{18}\selectfont\bfseries\color{ReportNavy}\@reporttype\par}\vspace{8pt}
    {\bfseries\@coursetitle\par}\vspace{14pt}
    {\color{ReportNavy}\bfseries PROJECT 6\par}\vspace{7pt}
    {\fontsize{20}{22}\selectfont\bfseries\color{ReportNavy}\@titlefirst\par}\vspace{6pt}
    {\fontsize{16}{18}\selectfont\bfseries\color{ReportNavy}\@titlesecond\par}\vspace{20pt}
    {\bfseries Giảng viên hướng dẫn\enspace\@supervisorname\par}\vspace{12pt}
    \begingroup\ReportCellFont\setlength{\tabcolsep}{6pt}\arrayrulecolor{ReportRule}%
    \begin{tabular}{|>{\raggedright\arraybackslash}m{5.65cm}|>{\centering\arraybackslash}m{2.65cm}|>{\raggedleft\arraybackslash}m{5.3cm}|}
      \hline\rowcolor{ReportLight}
      \reporttablehead{Sinh viên thực hiện} & \reporttablehead{MSSV} & \reporttablehead{Mức độ hoàn thành} \\ \hline
      \@students
    \end{tabular}\endgroup\par\vspace{12pt}
    \href{\@projectrepo}{Kho mã nguồn của đồ án}\par\vspace{105pt}
    {\bfseries\@reporttime\par}
  \end{center}\end{minipage}\par\endgroup
  \clearpage}
\endinput
