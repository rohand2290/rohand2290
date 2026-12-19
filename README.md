<div align="center">

<h1>Rohan Deshpande</h1>

<p><em>Math & CS @ UCLA · building distributed systems for healthcare & lab automation</em></p>

<a href="https://rdesh.xyz"><img src="https://img.shields.io/badge/rdesh.xyz-1f2328?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Website"/></a>&nbsp;<a href="https://www.linkedin.com/in/rohan-deshpande-423b36235/"><img src="https://img.shields.io/badge/LinkedIn-0A66C2?style=for-the-badge&logo=data:image/svg%2Bxml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCI%2BPHBhdGggZmlsbD0id2hpdGUiIGQ9Ik0yMC40NSAyMC40NWgtMy41NXYtNS41N2MwLTEuMzMtLjAzLTMuMDQtMS44NS0zLjA0LTEuODUgMC0yLjE0IDEuNDUtMi4xNCAyLjk0djUuNjdIOS4zNVY5aDMuNDF2MS41NmguMDVjLjQ4LS45IDEuNjQtMS44NSAzLjM3LTEuODUgMy42IDAgNC4yNyAyLjM3IDQuMjcgNS40NnY2LjI4ek01LjM0IDcuNDNhMi4wNiAyLjA2IDAgMSAxIDAtNC4xMiAyLjA2IDIuMDYgMCAwIDEgMCA0LjEyek03LjEyIDIwLjQ1SDMuNTZWOWgzLjU2djExLjQ1ek0yMi4yMiAwSDEuNzdDLjc5IDAgMCAuNzcgMCAxLjczdjIwLjU0QzAgMjMuMjMuNzkgMjQgMS43NyAyNGgyMC40NWMuOTggMCAxLjc4LS43NyAxLjc4LTEuNzNWMS43M0MyNCAuNzcgMjMuMiAwIDIyLjIyIDB6Ii8%2BPC9zdmc%2B" alt="LinkedIn"/></a>

</div>

<br/>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/code-graph-dark.svg">
  <img src="assets/code-graph-light.svg" alt="Animated graph of my projects since 2019, linked to the languages they are written in and grouped by spectral clustering. Featured: Quire, ProteinLens, spectrolith, SchemaLoom, BruinBites, CytoFlow, Glutaview and more">
</picture>

<sub>My projects since 2019, grouped by spectral clustering. Once the graph has grown it vibrates in its normal modes: nodes move along Laplacian eigenvectors 2–5, each at a frequency proportional to √λ.</sub>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/code-graph-3d-dark.png">
  <img src="assets/code-graph-3d-light.png" width="100%" alt="The same graph in 3D, slowly turning about its longest axis: repositories are lit spheres, languages are glass cubes, featured projects are ringed">
</picture>

<sub>The same graph in 3D, laid out from three eigenvectors and ray-traced in <a href="scripts/render3d">Rust + wgpu</a> on a GitHub runner with no GPU (Mesa's lavapipe software Vulkan driver). Both are rebuilt weekly by a <a href=".github/workflows/code-graph.yml">GitHub Action</a>.</sub>

## About

I'm a student at UCLA studying Math/CS. My love for technology and programming started when I installed [Lubuntu](https://lubuntu.me/) on my mom's old Dell Inspiron from 2006 and got to mess around with a Linux terminal. In high school I wrote small scripts to automate tasks and dabbled in Discord bots and social-media-style web apps with Spring Boot and React. Eventually those projects became something I did on the side, as I put more of my effort into polishing my high school profile.

I started college as a premed student with my eyes set on psychiatry or something involving the mind, then realized I liked numbers and code more than biology and anatomy. Now I'm interested in using the same Spring Boot stack to build high-performance distributed systems. Right now that means healthcare administration and electronic health records (EHRs), and I'd like to work on lab automation and blogging systems too. I also enjoy the occasional "dumb" pet project, like a message broker in [Lean](https://lean-lang.org/).

> [!NOTE]
> I tend to think about software as the composition of individual parts, each specialized in its own function. That comes from using Unix and its philosophy of small, composable tools that work together on bigger problems. The same idea carries over to large systems and infrastructure, where things get split into microservices that talk to each other and scale up or down with load.

## Experience

<table>
  <tr>
    <td width="200"><b>Roche</b><br/><sub>Jun 2026 – Sep 2026</sub></td>
    <td><b>Software Engineering Intern</b><br/>Worked on backend infrastructure for DNA sequencing pipelines and NIPT lab automation.</td>
  </tr>
  <tr>
    <td width="200"><b>VetsEZ</b><br/><sub>Sep 2025 – Jun 2026</sub></td>
    <td><b>Software Engineering Intern</b><br/>Built OAuth-secured API endpoints for asynchronous, low-latency access to legacy VistA healthcare data.</td>
  </tr>
</table>

## Projects

<table>
  <tr>
    <td width="160" valign="top"><b><a href="https://github.com/rohand2290/quire">Quire</a></b></td>
    <td valign="top">Fast, keyboard-driven PDF reader for macOS with vim keys, reference previews, split view and highlights.<br/><img src="https://img.shields.io/badge/Rust-1f2328?style=flat-square&logo=rust&logoColor=white" alt="Rust"/> <img src="https://img.shields.io/badge/wgpu-1f2328?style=flat-square&logo=webgpu&logoColor=white" alt="wgpu"/> <img src="https://img.shields.io/badge/Metal-1f2328?style=flat-square&logo=apple&logoColor=white" alt="Metal"/> <img src="https://img.shields.io/badge/PDFKit-1f2328?style=flat-square&logo=apple&logoColor=white" alt="PDFKit"/> <img src="https://img.shields.io/badge/AppKit-1f2328?style=flat-square&logo=apple&logoColor=white" alt="AppKit"/> <img src="https://img.shields.io/badge/SQLite-1f2328?style=flat-square&logo=sqlite&logoColor=0F80CC" alt="SQLite"/></td>
  </tr>
  <tr>
    <td width="160" valign="top"><b><a href="https://github.com/rohand2290/proteinlens">ProteinLens</a></b></td>
    <td valign="top">Spectral graph analysis on protein-protein interaction networks, using Laplacian construction and eigenvector embedding over STRING DB, validated against known clusters.<br/><img src="https://img.shields.io/badge/Spring_Boot-1f2328?style=flat-square&logo=springboot&logoColor=6DB33F" alt="Spring Boot"/> <img src="https://img.shields.io/badge/Kafka-1f2328?style=flat-square&logo=apachekafka&logoColor=white" alt="Kafka"/> <img src="https://img.shields.io/badge/Neo4j-1f2328?style=flat-square&logo=neo4j&logoColor=4581C3" alt="Neo4j"/> <img src="https://img.shields.io/badge/Docker-1f2328?style=flat-square&logo=docker&logoColor=2496ED" alt="Docker"/> <img src="assets/badge-aws.svg" alt="AWS"/> <img src="https://img.shields.io/badge/Kubernetes-1f2328?style=flat-square&logo=kubernetes&logoColor=326CE5" alt="Kubernetes"/></td>
  </tr>
  <tr>
    <td width="160" valign="top"><b><a href="https://github.com/schemaloom">SchemaLoom</a></b></td>
    <td valign="top">Schema-first LLM extraction pipelines that turn unstructured text into validated JSON DAGs via Gemini/LangChain.<br/><img src="https://img.shields.io/badge/TypeScript-1f2328?style=flat-square&logo=typescript&logoColor=3178C6" alt="TypeScript"/> <img src="https://img.shields.io/badge/Zod-1f2328?style=flat-square&logo=zod&logoColor=408AFF" alt="Zod"/> <img src="https://img.shields.io/badge/Docker-1f2328?style=flat-square&logo=docker&logoColor=2496ED" alt="Docker"/> <img src="https://img.shields.io/badge/Hono-1f2328?style=flat-square&logo=hono&logoColor=E36002" alt="Hono"/> <img src="https://img.shields.io/badge/LangChain-1f2328?style=flat-square&logo=langchain&logoColor=white" alt="LangChain"/> <img src="https://img.shields.io/badge/Gemini-1f2328?style=flat-square&logo=googlegemini&logoColor=8E75B2" alt="Gemini"/></td>
  </tr>
  <tr>
    <td width="160" valign="top"><b><a href="https://github.com/Bruin-Bites">BruinBites</a></b></td>
    <td valign="top">Campus app for finding food deals and generating cheap recipes on the fly with RAG.<br/><img src="https://img.shields.io/badge/JavaScript-1f2328?style=flat-square&logo=javascript&logoColor=F7DF1E" alt="JavaScript"/> <img src="https://img.shields.io/badge/Gemini-1f2328?style=flat-square&logo=googlegemini&logoColor=8E75B2" alt="Gemini"/> <img src="https://img.shields.io/badge/LangChain-1f2328?style=flat-square&logo=langchain&logoColor=white" alt="LangChain"/> <img src="https://img.shields.io/badge/Axios-1f2328?style=flat-square&logo=axios&logoColor=8A63F0" alt="Axios"/></td>
  </tr>
  <tr>
    <td width="160" valign="top"><b><a href="https://github.com/rohand2290/cytoscape-data-pipeline">CytoFlow</a></b></td>
    <td valign="top">Pipeline turning pathway/disease queries into SVGs and <code>.cyjs</code> files via headless Cytoscape.<br/><img src="https://img.shields.io/badge/FastAPI-1f2328?style=flat-square&logo=fastapi&logoColor=009688" alt="FastAPI"/> <img src="https://img.shields.io/badge/Docker-1f2328?style=flat-square&logo=docker&logoColor=2496ED" alt="Docker"/> <img src="https://img.shields.io/badge/Java-1f2328?style=flat-square&logo=openjdk&logoColor=white" alt="Java"/> <img src="https://img.shields.io/badge/py4cytoscape-1f2328?style=flat-square&logo=python&logoColor=FFD43B" alt="py4cytoscape"/></td>
  </tr>
  <tr>
    <td width="160" valign="top"><b><a href="https://github.com/rohand2290/glutothyination-db">Glutaview</a></b></td>
    <td valign="top">Frontend for browsing proteins involved in glutathionylation.<br/><img src="https://img.shields.io/badge/Next.js-1f2328?style=flat-square&logo=nextdotjs&logoColor=white" alt="Next.js"/> <img src="https://img.shields.io/badge/TypeScript-1f2328?style=flat-square&logo=typescript&logoColor=3178C6" alt="TypeScript"/> <img src="https://img.shields.io/badge/Jupyter-1f2328?style=flat-square&logo=jupyter&logoColor=F37626" alt="Jupyter"/></td>
  </tr>
</table>

## Outside of code

Reading about history & geopolitics &nbsp;·&nbsp; Writing articles &nbsp;·&nbsp; Lifting &nbsp;·&nbsp; Volunteering at local shelters & nonprofits &nbsp;·&nbsp; Hiking
