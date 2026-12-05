GitHub org administration: scope and limits
===========================================

This page sets out what the community org administrator for the
`LMCache GitHub organization <https://github.com/LMCache>`_ may do, and what stays with engineering.
Engineering keeps full control of the code and everything that ships from it.

Today the community org administrator is Karsten Wade (`@quaid <https://github.com/quaid>`_).
He runs community and org administration, so the project has an org administrator who is not a core engineer.
That keeps community administration separate from control of the code.

GitHub cannot narrow the Owner role, so this policy does it.
An owner can change any repository, secret, workflow, or setting in the org.
The community org administrator uses only the powers listed under "What the community org administrator will do" and asks engineering first for everything else.

On this page, *engineering* means the LMCache tech lead (today, Yihua Cheng) or a maintainer he names.
*Approval* means engineering saying yes in writing, in a GitHub issue or Slack thread that can be linked later.

Scope
-----

The default rule: any repository that ships code, packages, images, or benchmarks other people run is protected unless engineering says otherwise.

.. list-table::
   :header-rows: 1
   :widths: 20 50 30

   * - Zone
     - What it covers
     - Who controls it
   * - Protected repositories
     - LMCache, LMCache-Ascend, lmcache_l2_plugins, lmcache_device_plugins,
       LMCache_inprocess, LMCache-Layerwise, vllm-cpu, the CI repositories,
       and any new repository that ships code
     - Engineering
   * - Protected org settings
     - Actions secrets and variables, Actions and runner policies, GitHub Apps
       and OAuth apps with write access, rulesets and branch protection,
       package and container publishing, security and token policies, and base
       member permissions
     - Engineering
   * - Community and content
     - lmcache-design-system, the org profile and README, Discussions, and
       community health files that do not touch code. lmcache-blogs and the
       docs site join this zone once engineering has checked their deploy
       workflows.
     - Community org administrator, with normal review from repository
       maintainers
   * - Membership and teams
     - Inviting and removing members, creating teams, onboarding, and
       offboarding
     - Community org administrator, within the limits below
   * - Inactive repositories
     - Repositories with no activity in over a year (for example
       lmcache-server, lmcache-vllm, and demo)
     - Engineering decides whether to archive, keep, or move each one; the
       community org administrator can propose

Engineering can move a repository between zones at any time by saying so in writing.

What the community org administrator will do
--------------------------------------------

These are the tasks the community org administrator may do without asking first.

- Invite people to the org as members with the base (read) permission.
- Remove members who have left, at their request, or after engineering agrees.
- Create and manage teams for community work, and add people to them.
  A team that grants write access to a protected repository needs engineering approval first.
- Create new repositories for community, docs, design, and content work, and manage their settings, including giving members write or maintain access.
  New repositories that run their own workflows wait until engineering has scoped org secrets and shared self-hosted runners to specific repositories.
- Edit the org profile, README, description, links, and Discussions.
- Moderate: block abusive users, lock spam threads, and hide abusive comments across the org.
- Read the audit log and security overview to support engineering.
- Inventory repositories, members, apps, and secrets for engineering to review, without changing them.

What needs engineering approval first
-------------------------------------

The community org administrator does none of the following without written engineering approval.

- Push, merge, approve, or bypass review on a protected repository using owner rights.
  Normal triage work is unchanged.
- Change branch protection, rulesets, CODEOWNERS, or required checks.
- Create, read, change, or delete Actions secrets, variables, environments, or deploy keys.
- Change workflows, runners, or Actions policies, or anything that publishes to PyPI, container registries, or GitHub Releases.
- Install, approve, or change the permissions of GitHub Apps, OAuth apps, or webhooks that can write to code.
- Give anyone write, maintain, or admin access to a protected repository, or make anyone an org owner.
- Change base member permissions, two-factor rules, or personal access token policies.
- Rename, transfer, archive, delete, or change the visibility of any protected repository.
- Transfer the org or any repository to another owner or organization.
  The community org administrator can prepare such a move; engineering makes it.

Account security
----------------

Every owner account is an entry point to PyPI and the project's container images.
The community org administrator signs in to GitHub with a hardware security key.

Emergencies and transparency
----------------------------

In an emergency, the community org administrator may take one containing action before getting approval.
Emergencies are a compromised account, a leaked secret, or active abuse.
Containing actions are removing a member's access, blocking a user, or locking a thread.
Removing another org owner is never a containing action.
The community org administrator tells engineering the same day, and engineering decides what happens next.
The community org administrator does not rotate secrets or change code to fix the problem.

Every owner action is logged in a pinned issue in a community repository, with the date, the action, and the approval link where one is needed.
Engineering can check that log against the GitHub audit log at any time.

Engineering stays in control of the role itself.
The tech lead remains an owner, and engineering can remove the community org administrator's owner role at any time without discussion.

Review and governance changes
-----------------------------

This policy stays in force until a formal technical governance structure replaces it.
Should the project join a foundation or another governing body in the future, that body's charter would decide who holds owner rights and how maintainers control the code.

The community org administrator and engineering review this policy every six months, or sooner if either of them asks.
Any change needs written agreement from both.
